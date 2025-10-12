import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
import re
import torch
from transformers import AutoTokenizer, AutoModel
from PIL import Image
import requests
from io import BytesIO
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# FEATURE EXTRACTION FUNCTIONS
# ============================================================================

def extract_text_features(catalog_content):
    """Extract statistical and semantic features from catalog text"""
    features = {}
    
    # Basic text statistics
    features['text_length'] = len(str(catalog_content))
    features['word_count'] = len(str(catalog_content).split())
    features['avg_word_length'] = np.mean([len(word) for word in str(catalog_content).split()])
    
    # Extract Item Pack Quantity (IPQ)
    ipq_match = re.search(r'IPQ[:\s]*(\d+)', str(catalog_content), re.IGNORECASE)
    features['ipq'] = int(ipq_match.group(1)) if ipq_match else 1
    
    # Numerical values (likely specs, prices, quantities)
    numbers = re.findall(r'\d+\.?\d*', str(catalog_content))
    if numbers:
        numbers = [float(n) for n in numbers]
        features['num_count'] = len(numbers)
        features['max_number'] = max(numbers)
        features['min_number'] = min(numbers)
        features['avg_number'] = np.mean(numbers)
    else:
        features['num_count'] = 0
        features['max_number'] = 0
        features['min_number'] = 0
        features['avg_number'] = 0
    
    # Brand/quality indicators
    premium_keywords = ['premium', 'professional', 'deluxe', 'luxury', 'pro']
    budget_keywords = ['basic', 'standard', 'economy', 'budget']
    
    text_lower = str(catalog_content).lower()
    features['premium_count'] = sum(keyword in text_lower for keyword in premium_keywords)
    features['budget_count'] = sum(keyword in text_lower for keyword in budget_keywords)
    
    # Special characters and formatting
    features['exclamation_count'] = str(catalog_content).count('!')
    features['capital_ratio'] = sum(1 for c in str(catalog_content) if c.isupper()) / max(len(str(catalog_content)), 1)
    
    return features


def extract_text_embeddings(texts, model_name='sentence-transformers/all-MiniLM-L6-v2'):
    """Extract semantic embeddings using a transformer model"""
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name)
        
        embeddings = []
        batch_size = 32
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            inputs = tokenizer(batch, padding=True, truncation=True, 
                             max_length=128, return_tensors='pt')
            
            with torch.no_grad():
                outputs = model(**inputs)
                # Mean pooling
                batch_embeddings = outputs.last_hidden_state.mean(dim=1)
                embeddings.append(batch_embeddings.numpy())
        
        return np.vstack(embeddings)
    except Exception as e:
        print(f"Error in text embeddings: {e}")
        # Return zero embeddings as fallback
        return np.zeros((len(texts), 384))


def load_and_preprocess_image(image_url, target_size=(224, 224)):
    """Download and preprocess image"""
    try:
        response = requests.get(image_url, timeout=5)
        img = Image.open(BytesIO(response.content)).convert('RGB')
        img = img.resize(target_size)
        return np.array(img) / 255.0
    except Exception as e:
        # Return blank image on failure
        return np.zeros((target_size[0], target_size[1], 3))


def extract_basic_image_features(image_array):
    """Extract basic statistical features from images"""
    features = {}
    
    # Color statistics
    for i, channel in enumerate(['red', 'green', 'blue']):
        features[f'{channel}_mean'] = image_array[:, :, i].mean()
        features[f'{channel}_std'] = image_array[:, :, i].std()
    
    # Overall brightness
    features['brightness'] = image_array.mean()
    features['contrast'] = image_array.std()
    
    # Color dominance
    features['color_variance'] = np.var([
        image_array[:, :, 0].mean(),
        image_array[:, :, 1].mean(),
        image_array[:, :, 2].mean()
    ])
    
    return features


# ============================================================================
# MAIN PIPELINE
# ============================================================================

class ProductPricePredictor:
    def __init__(self):
        self.text_scaler = StandardScaler()
        self.image_scaler = StandardScaler()
        self.models = []
        
    def prepare_features(self, df, use_images=True):
        """Prepare all features from the dataset"""
        print("Extracting text features...")
        
        # Extract text statistical features
        text_features_list = []
        for idx, row in df.iterrows():
            if idx % 1000 == 0:
                print(f"Processing row {idx}/{len(df)}")
            text_features_list.append(extract_text_features(row['catalog_content']))
        
        text_features_df = pd.DataFrame(text_features_list)
        
        # Optional: Add text embeddings for better semantic understanding
        #print("Extracting text embeddings...")
        #text_embeddings = extract_text_embeddings(df['catalog_content'].tolist())
        #embedding_df = pd.DataFrame(text_embeddings, columns=[f'emb_{i}' for i in range(text_embeddings.shape[1])])
        #features_df = pd.concat([text_features_df, embedding_df], axis=1)
            
        features_df = text_features_df
        
        # Optional: Add image features
        if use_images:
            print("Extracting image features...")
            image_features_list = []
            for idx, row in df.iterrows():
                if idx % 100 == 0:
                    print(f"Processing image {idx}/{len(df)}")
                img_array = load_and_preprocess_image(row['image_link'])
                image_features_list.append(extract_basic_image_features(img_array))
            
            image_features_df = pd.DataFrame(image_features_list)
            features_df = pd.concat([features_df, image_features_df], axis=1)
        
        return features_df
    
    def train(self, X_train, y_train):
        """Train ensemble of models"""
        print("Training models...")
        
        # Scale features
        X_train_scaled = self.text_scaler.fit_transform(X_train)
        
        # Model 1: Gradient Boosting
        print("Training Gradient Boosting...")
        gbr = GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=7,
            min_samples_split=5,
            min_samples_leaf=2,
            subsample=0.8,
            random_state=42
        )
        gbr.fit(X_train_scaled, y_train)
        self.models.append(('gbr', gbr))
        
        # Model 2: Random Forest
        print("Training Random Forest...")
        rfr = RandomForestRegressor(
            n_estimators=150,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        rfr.fit(X_train_scaled, y_train)
        self.models.append(('rfr', rfr))
        
        print(f"Trained {len(self.models)} models")
    
    def predict(self, X_test):
        """Make predictions using ensemble"""
        X_test_scaled = self.text_scaler.transform(X_test)
        
        predictions = []
        for name, model in self.models:
            pred = model.predict(X_test_scaled)
            predictions.append(pred)
        
        # Ensemble: weighted average
        final_pred = np.average(predictions, axis=0, weights=[0.6, 0.4])
        
        # Ensure positive prices
        final_pred = np.maximum(final_pred, 0.01)
        
        return final_pred


# ============================================================================
# EXECUTION
# ============================================================================

def main():
    # Load data
    print("Loading data...")
    train_df = pd.read_csv('dataset/train.csv')
    test_df = pd.read_csv('dataset/test.csv')
    
    print(f"Train size: {len(train_df)}, Test size: {len(test_df)}")
    
    # Prepare features
    predictor = ProductPricePredictor()
    
    print("\n=== Processing Training Data ===")
    X_train_features = predictor.prepare_features(train_df, use_images=False)
    y_train = train_df['price'].values
    
    # Handle any NaN values
    X_train_features = X_train_features.fillna(0)
    
    # Train model
    print("\n=== Training Model ===")
    predictor.train(X_train_features, y_train)
    
    # Validate on a holdout set
    X_temp, X_val, y_temp, y_val = train_test_split(
        X_train_features, y_train, test_size=0.1, random_state=42
    )
    val_pred = predictor.predict(X_val)
    smape = np.mean(np.abs(val_pred - y_val) / ((np.abs(y_val) + np.abs(val_pred)) / 2))
    print(f"Validation SMAPE: {smape:.4f}")
    
    # Predict on test set
    print("\n=== Processing Test Data ===")
    X_test_features = predictor.prepare_features(test_df, use_images=False)
    X_test_features = X_test_features.fillna(0)
    
    print("\n=== Making Predictions ===")
    test_predictions = predictor.predict(X_test_features)
    
    # Create submission file
    submission = pd.DataFrame({
        'sample_id': test_df['sample_id'],
        'price': test_predictions
    })
    
    submission.to_csv('test_out.csv', index=False)
    print("\n=== Submission file created: test_out.csv ===")
    print(f"Predicted {len(submission)} prices")
    print(f"Price range: ${submission['price'].min():.2f} - ${submission['price'].max():.2f}")
    print(f"Mean price: ${submission['price'].mean():.2f}")


if __name__ == "__main__":
    main()
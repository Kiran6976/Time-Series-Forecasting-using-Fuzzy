import numpy as np
import skfuzzy as fuzz

class IntuitionisticFuzzyPredictor:
    """
    Intuitionistic Fuzzy Logic predictor for stock price prediction
    Uses membership, non-membership, and hesitation degrees
    """
    
    def __init__(self, lookback=5):
        self.lookback = lookback
        self.membership_functions = {}
        self.non_membership_functions = {}
        self.min_val = None
        self.max_val = None
        
    def _calculate_membership(self, value, center, width):
        """Calculate membership degree"""
        if width < 1e-10:
            return 1.0 if abs(value - center) < 1e-10 else 0.0
        return np.exp(-((value - center) ** 2) / (2 * width ** 2))
    
    def _calculate_non_membership(self, value, center, width):
        """Calculate non-membership degree"""
        membership = self._calculate_membership(value, center, width)
        return 1 - membership ** 0.5
    
    def _calculate_hesitation(self, membership, non_membership):
        """Calculate hesitation degree (intuitionistic fuzzy component)"""
        return 1 - membership - non_membership
    
    def _create_intuitionistic_fuzzy_sets(self, data):
        """Create intuitionistic fuzzy sets for different price levels"""
        centers = {
            'low': np.percentile(data, 25),
            'medium': np.percentile(data, 50),
            'high': np.percentile(data, 75)
        }
        
        width = (np.max(data) - np.min(data)) / 6
        width = max(width, 1.0)
        
        return centers, width
    
    def train(self, X_train, y_train):
        """Train the intuitionistic fuzzy model"""
        self.min_val = np.min(X_train)
        self.max_val = np.max(X_train)
        
        all_data = np.concatenate([X_train.flatten(), y_train])
        self.centers, self.width = self._create_intuitionistic_fuzzy_sets(all_data)
        
    def _fuzzy_inference(self, sequence):
        """Perform intuitionistic fuzzy inference"""
        current_price = sequence[-1]
        
        price_trend = (sequence[-1] - sequence[0]) / (sequence[0] + 1e-10)
        recent_trend = (sequence[-1] - sequence[-3]) / (sequence[-3] + 1e-10) if len(sequence) >= 3 else 0
        
        memberships = {}
        non_memberships = {}
        hesitations = {}
        
        for level in ['low', 'medium', 'high']:
            memberships[level] = self._calculate_membership(current_price, self.centers[level], self.width)
            non_memberships[level] = self._calculate_non_membership(current_price, self.centers[level], self.width)
            hesitations[level] = self._calculate_hesitation(memberships[level], non_memberships[level])
        
        if price_trend > 0.02:
            target_level = 'high'
        elif price_trend < -0.02:
            target_level = 'low'
        else:
            target_level = 'medium'
        
        mu = memberships[target_level]
        nu = non_memberships[target_level]
        pi = hesitations[target_level]
        
        intuitionistic_score = mu - nu + 0.5 * pi
        
        predicted_change = intuitionistic_score * 0.05
        
        if recent_trend > 0.01:
            predicted_change += 0.01
        elif recent_trend < -0.01:
            predicted_change -= 0.01
        
        predicted_price = current_price * (1 + predicted_change)
        
        predicted_price = np.clip(predicted_price, 
                                  self.centers['low'] * 0.9, 
                                  self.centers['high'] * 1.1)
        
        return predicted_price
    
    def predict(self, X_test):
        """Make predictions using intuitionistic fuzzy logic"""
        predictions = []
        
        for sequence in X_test:
            pred_value = self._fuzzy_inference(sequence)
            predictions.append(pred_value)
        
        return np.array(predictions)

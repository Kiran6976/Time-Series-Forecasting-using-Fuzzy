import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

class RoughSetFuzzyPredictor:
    """
    Rough Set Fuzzy Logic predictor for stock price prediction
    Uses rough set theory combined with fuzzy logic
    """
    
    def __init__(self, lookback=5):
        self.lookback = lookback
        self.fuzzy_system = None
        self.min_val = None
        self.max_val = None
        
    def _create_fuzzy_system(self):
        """Create fuzzy inference system"""
        price_change = ctrl.Antecedent(np.arange(-1, 1.1, 0.1), 'price_change')
        volume_change = ctrl.Antecedent(np.arange(-1, 1.1, 0.1), 'volume_change')
        trend = ctrl.Antecedent(np.arange(-1, 1.1, 0.1), 'trend')
        prediction = ctrl.Consequent(np.arange(-1, 1.1, 0.1), 'prediction')
        
        price_change['low'] = fuzz.trimf(price_change.universe, [-1, -1, 0])
        price_change['medium'] = fuzz.trimf(price_change.universe, [-0.5, 0, 0.5])
        price_change['high'] = fuzz.trimf(price_change.universe, [0, 1, 1])
        
        volume_change['low'] = fuzz.trimf(volume_change.universe, [-1, -1, 0])
        volume_change['medium'] = fuzz.trimf(volume_change.universe, [-0.5, 0, 0.5])
        volume_change['high'] = fuzz.trimf(volume_change.universe, [0, 1, 1])
        
        trend['down'] = fuzz.trimf(trend.universe, [-1, -1, 0])
        trend['stable'] = fuzz.trimf(trend.universe, [-0.5, 0, 0.5])
        trend['up'] = fuzz.trimf(trend.universe, [0, 1, 1])
        
        prediction['down'] = fuzz.trimf(prediction.universe, [-1, -1, 0])
        prediction['stable'] = fuzz.trimf(prediction.universe, [-0.5, 0, 0.5])
        prediction['up'] = fuzz.trimf(prediction.universe, [0, 1, 1])
        
        rule1 = ctrl.Rule(price_change['high'] & trend['up'], prediction['up'])
        rule2 = ctrl.Rule(price_change['low'] & trend['down'], prediction['down'])
        rule3 = ctrl.Rule(price_change['medium'] & trend['stable'], prediction['stable'])
        rule4 = ctrl.Rule(volume_change['high'] & trend['up'], prediction['up'])
        rule5 = ctrl.Rule(volume_change['low'] & trend['down'], prediction['down'])
        
        return ctrl.ControlSystem([rule1, rule2, rule3, rule4, rule5])
    
    def _calculate_rough_boundaries(self, data):
        """Calculate rough set boundaries (lower and upper approximations)"""
        lower_bound = np.percentile(data, 25)
        upper_bound = np.percentile(data, 75)
        return lower_bound, upper_bound
    
    def train(self, X_train, y_train):
        """Train the rough set fuzzy model"""
        self.min_val = np.min(X_train)
        self.max_val = np.max(X_train)
        
        self.fuzzy_ctrl = self._create_fuzzy_system()
        self.fuzzy_sim = ctrl.ControlSystemSimulation(self.fuzzy_ctrl)
        
        self.rough_lower, self.rough_upper = self._calculate_rough_boundaries(y_train)
        
    def predict(self, X_test):
        """Make predictions using rough set fuzzy logic"""
        predictions = []
        
        for sequence in X_test:
            price_changes = np.diff(sequence) / (sequence[:-1] + 1e-10)
            avg_price_change = np.mean(price_changes)
            
            trend_val = (sequence[-1] - sequence[0]) / (sequence[0] + 1e-10)
            
            volume_change_val = 0.0
            
            avg_price_change = np.clip(avg_price_change, -1, 1)
            trend_val = np.clip(trend_val, -1, 1)
            volume_change_val = np.clip(volume_change_val, -1, 1)
            
            try:
                self.fuzzy_sim.input['price_change'] = avg_price_change
                self.fuzzy_sim.input['volume_change'] = volume_change_val
                self.fuzzy_sim.input['trend'] = trend_val
                
                self.fuzzy_sim.compute()
                
                pred_change = self.fuzzy_sim.output['prediction']
                pred_value = sequence[-1] * (1 + pred_change)
                
                if pred_value < self.rough_lower:
                    pred_value = self.rough_lower
                elif pred_value > self.rough_upper:
                    pred_value = self.rough_upper
                
                predictions.append(pred_value)
            except:
                predictions.append(sequence[-1])
        
        return np.array(predictions)

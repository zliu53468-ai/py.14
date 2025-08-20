import numpy as np
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Conv1D, MaxPooling1D, Flatten
from tensorflow.keras.optimizers import Adam
import joblib
import os
from datetime import datetime
import threading
import logging

# 配置日誌
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = Flask(__name__)
# 修正 CORS: 在生產環境中請務必將 origins 限制為您的前端域名，以提高安全性。
# 範例: CORS(app, resources={r"/*": {"origins": ["http://localhost:3000", "https://your-frontend-domain.com"]}}, supports_credentials=True)
CORS(app, resources={r"/*": {"origins": "*"}}, supports_credentials=True)


# 模型保存路徑
MODEL_DIR = 'models'
if not os.path.exists(MODEL_DIR):
    os.makedirs(MODEL_DIR)

class AdvancedBaccaratModel:
    def __init__(self, window_size=10):
        self.window_size = window_size
        self.history = []
        self.le = LabelEncoder()
        self.le.fit(["庄", "闲", "和"])
        
        self.models = {
            'xgb': XGBClassifier(n_estimators=200, random_state=42, max_depth=6),
            'random_forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'lstm': None,
            'cnn': None
        }
        
        self.model_weights = {
            'xgb': 0.35,
            'random_forest': 0.25,
            'lstm': 0.25,
            'cnn': 0.15
        }
        
        self.is_trained = False
        self.is_training = False  # 添加訓練狀態標誌
        self.training_lock = threading.Lock()  # 添加訓練鎖
        
        self._load_models()

    def _build_lstm_model(self):
        model = Sequential([
            LSTM(64, input_shape=(self.window_size, 1), return_sequences=True),
            Dropout(0.3),
            LSTM(32),
            Dropout(0.3),
            Dense(16, activation='relu'),
            Dense(3, activation='softmax')
        ])
        model.compile(optimizer=Adam(learning_rate=0.001), 
                      loss='sparse_categorical_crossentropy', 
                      metrics=['accuracy'])
        return model

    def _build_cnn_model(self):
        model = Sequential([
            Conv1D(32, 3, activation='relu', input_shape=(self.window_size, 1)),
            MaxPooling1D(2),
            Conv1D(64, 2, activation='relu'),
            Flatten(),
            Dense(32, activation='relu'),
            Dropout(0.3),
            Dense(3, activation='softmax')
        ])
        model.compile(optimizer=Adam(learning_rate=0.001), 
                      loss='sparse_categorical_crossentropy', 
                      metrics=['accuracy'])
        return model

    def _save_models(self):
        try:
            joblib.dump(self.models['xgb'], os.path.join(MODEL_DIR, 'xgb_model.pkl'))
            logger.info("XGBoost 模型已保存。")
        except Exception as e:
            logger.error(f"保存 XGBoost 模型失敗: {e}")
        
        try:
            joblib.dump(self.models['random_forest'], os.path.join(MODEL_DIR, 'rf_model.pkl'))
            logger.info("Random Forest 模型已保存。")
        except Exception as e:
            logger.error(f"保存 Random Forest 模型失敗: {e}")
        
        try:
            # 確保模型已建立，才能保存
            if self.models['lstm'] and getattr(self.models['lstm'], 'built', False):
                self.models['lstm'].save(os.path.join(MODEL_DIR, 'lstm_model.h5'))
                logger.info("LSTM 模型已保存。")
            else:
                logger.warning("LSTM 模型未建立或未訓練，跳過保存。")
        except Exception as e:
            logger.error(f"保存 LSTM 模型失敗: {e}")

        try:
            if self.models['cnn'] and getattr(self.models['cnn'], 'built', False):
                self.models['cnn'].save(os.path.join(MODEL_DIR, 'cnn_model.h5'))
                logger.info("CNN 模型已保存。")
            else:
                logger.warning("CNN 模型未建立或未訓練，跳過保存。")
        except Exception as e:
            logger.error(f"保存 CNN 模型失敗: {e}")
        
        logger.info("所有模型保存嘗試完成。")


    def _load_models(self):
        self.is_trained = False # 先假設未訓練
        # 單獨處理每個模型的載入，以提供更細粒度的錯誤訊息
        try:
            xgb_path = os.path.join(MODEL_DIR, 'xgb_model.pkl')
            if os.path.exists(xgb_path):
                self.models['xgb'] = joblib.load(xgb_path)
                logger.info("XGBoost 模型載入成功。")
            else:
                logger.info("XGBoost 模型文件不存在。")
        except Exception as e:
            logger.error(f"載入 XGBoost 模型失敗: {e}")

        try:
            rf_path = os.path.join(MODEL_DIR, 'rf_model.pkl')
            if os.path.exists(rf_path):
                self.models['random_forest'] = joblib.load(rf_path)
                logger.info("Random Forest 模型載入成功。")
            else:
                logger.info("Random Forest 模型文件不存在。")
        except Exception as e:
            logger.error(f"載入 Random Forest 模型失敗: {e}")
        
        try:
            lstm_path = os.path.join(MODEL_DIR, 'lstm_model.h5')
            if os.path.exists(lstm_path):
                self.models['lstm'] = tf.keras.models.load_model(lstm_path)
                logger.info("LSTM 模型載入成功。")
            else:
                logger.info("LSTM 模型文件不存在，將建立新模型。")
                self.models['lstm'] = self._build_lstm_model()
        except Exception as e:
            logger.error(f"載入 LSTM 模型失敗: {e}，將建立新模型。")
            self.models['lstm'] = self._build_lstm_model()
        
        try:
            cnn_path = os.path.join(MODEL_DIR, 'cnn_model.h5')
            if os.path.exists(cnn_path):
                self.models['cnn'] = tf.keras.models.load_model(cnn_path)
                logger.info("CNN 模型載入成功。")
            else:
                logger.info("CNN 模型文件不存在，將建立新模型。")
                self.models['cnn'] = self._build_cnn_model()
        except Exception as e:
            logger.error(f"載入 CNN 模型失敗: {e}，將建立新模型。")
            self.models['cnn'] = self._build_cnn_model()

        # 檢查所有模型是否都已成功載入並看起來可用
        self.is_trained = all([
            (self.models['xgb'] is not None and hasattr(self.models['xgb'], 'classes_')),
            (self.models['random_forest'] is not None and hasattr(self.models['random_forest'], 'classes_')),
            (self.models['lstm'] is not None and getattr(self.models['lstm'], 'built', False)),
            (self.models['cnn'] is not None and getattr(self.models['cnn'], 'built', False))
        ])
        
        logger.info(f"模型載入完成，訓練狀態: {self.is_trained}")
        
    def _create_features(self, data):
        X, y = [], []
        if len(data) < self.window_size + 1:
            return np.array([]), np.array([])
            
        for i in range(len(data) - self.window_size):
            features = data[i:i+self.window_size]
            label = data[i+self.window_size]
            X.append(features)
            y.append(label)
        
        return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)

    def _prepare_deep_learning_data(self, X):
        if X.ndim == 2: 
            return X.reshape(X.shape[0], X.shape[1], 1)
        elif X.ndim == 1: 
            return X.reshape(1, X.shape[0], 1)
        return X

    def update_history(self, new_history):
        """更新歷史數據，確保與前端同步"""
        try:
            # 驗證標籤一致性
            valid_labels = set(self.le.classes_)
            received_labels = set(new_history)
            
            if not received_labels.issubset(valid_labels):
                invalid_labels = received_labels - valid_labels
                logger.warning(f"收到無效標籤: {invalid_labels}，已過濾")
            
            valid_history = [item for item in new_history if item in valid_labels]
            if valid_history:
                numeric_history = self.le.transform(valid_history).tolist()
                self.history = numeric_history
                # 保持歷史數據長度合理
                self.history = self.history[-10000:] # 與前端限制保持一致
                logger.info(f"更新歷史數據，當前長度: {len(self.history)}")
            else:
                logger.warning("更新歷史數據：無有效數據可追加。")
        except Exception as e:
            logger.error(f"更新歷史數據失敗: {e}")

    def train_models_with_history(self, history_data_from_frontend):
        """獨立的訓練方法，由 /retrain 路由調用"""
        # 檢查是否正在訓練
        if self.is_training:
            return "模型正在訓練中，請稍後再試"
            
        # 獲取訓練鎖
        if not self.training_lock.acquire(blocking=False):
            return "模型正在訓練中，請稍後再試"
            
        try:
            self.is_training = True
            
            if not history_data_from_frontend:
                logger.warning("訓練請求：無歷史數據可訓練。")
                self.is_trained = False
                return "無數據可訓練"

            clean_history = [item for item in history_data_from_frontend if item in self.le.classes_]
            if not clean_history:
                logger.warning("訓練請求：歷史數據中無有效標籤。")
                self.is_trained = False
                return "歷史數據無有效標籤"

            numeric_history = self.le.transform(clean_history).tolist()
            self.history = numeric_history

            if len(self.history) < self.window_size * 2:
                logger.warning(f"數據不足，需要至少 {self.window_size * 2} 個數據點才能訓練。當前: {len(self.history)}")
                self.is_trained = False
                return "數據量不足以訓練"
            
            X, y = self._create_features(self.history)
            
            if len(X) <= 0:
                logger.warning(f"訓練樣本過少 (建立特徵後): {len(X)}")
                self.is_trained = False
                return "訓練樣本過少"

            y_int = y.astype(int)  

            logger.info("開始訓練 XGBoost 和 Random Forest 模型...")
            self.models['xgb'].fit(X, y_int)  
            self.models['random_forest'].fit(X, y_int)  
            
            X_dl = self._prepare_deep_learning_data(X)
            logger.info("開始訓練深度學習模型 (LSTM, CNN)...")
            # 降低 epochs 數以減少訓練時間，避免服務超時
            self.models['lstm'].fit(X_dl, y_int, epochs=5, batch_size=16, verbose=0) # 從 50 降至 5
            self.models['cnn'].fit(X_dl, y_int, epochs=5, batch_size=16, verbose=0)   # 從 50 降至 5
            
            self.is_trained = True
            self._save_models()
            logger.info("所有模型訓練完成並已保存！")
            return "訓練完成"
                
        except Exception as e:
            logger.error(f"訓練過程中發生錯誤: {e}")
            self.is_trained = False
            return f"訓練失敗: {str(e)}"
        finally:
            self.is_training = False
            self.training_lock.release()

    def predict(self):
        # 檢查是否正在訓練
        if self.is_training:
            return "庄", 0.5, False, True  # 添加一個標誌表示正在訓練
            
        try:
            # 優先檢查數據是否足夠或模型是否未訓練
            if not self.is_trained or not self.history or len(self.history) < self.window_size:
                # 數據不足或模型未訓練時，回退到基於歷史數據的簡單統計
                if not self.history:
                    return "庄", 0.5, False, False # 無歷史數據
                
                counts = np.bincount(self.history, minlength=len(self.le.classes_))
                prediction_num = np.argmax(counts) if counts.sum() > 0 else 0
                confidence = counts[prediction_num] / len(self.history) if len(self.history) > 0 else 0.5
                logger.info(f"數據不足或模型未訓練，回退到簡單統計。預測: {self.le.inverse_transform([prediction_num])[0]}, 置信度: {confidence}")
                return self.le.inverse_transform([prediction_num])[0], float(confidence), self.is_trained, False

            current_sequence = np.array(self.history[-self.window_size:], dtype=np.float32)
            recent_features_ml = current_sequence.reshape(1, -1)  
            recent_features_dl = current_sequence.reshape(1, self.window_size, 1)
            
            all_probs = []
            
            try:
                # 確保模型存在且已訓練，才能進行預測
                if self.models['xgb'] is not None and hasattr(self.models['xgb'], 'classes_'):
                    xgb_proba = self.models['xgb'].predict_proba(recent_features_ml)[0]
                    all_probs.append(xgb_proba)
                else:
                    logger.warning("XGBoost 模型未就緒，跳過其預測。")

                if self.models['random_forest'] is not None and hasattr(self.models['random_forest'], 'classes_'):
                    rf_proba = self.models['random_forest'].predict_proba(recent_features_ml)[0]
                    all_probs.append(rf_proba)
                else:
                    logger.warning("Random Forest 模型未就緒，跳過其預測。")

                if self.models['lstm'] is not None and getattr(self.models['lstm'], 'built', False):
                    lstm_proba = self.models['lstm'].predict(recent_features_dl, verbose=0)[0]
                    all_probs.append(lstm_proba)
                else:
                    logger.warning("LSTM 模型未就緒，跳過其預測。")

                if self.models['cnn'] is not None and getattr(self.models['cnn'], 'built', False):
                    cnn_proba = self.models['cnn'].predict(recent_features_dl, verbose=0)[0]
                    all_probs.append(cnn_proba)
                else:
                    logger.warning("CNN 模型未就緒，跳過其預測。")

                if not all_probs: # 如果所有模型都未就緒，則拋出異常
                     raise Exception("沒有可用於預測的已訓練模型。")

            except Exception as model_predict_e:
                logger.error(f"單個模型預測失敗，可能未完全訓練: {model_predict_e}")
                raise model_predict_e # 重新拋出，以便外部捕獲並回退
            
            final_weighted_probs = np.zeros(len(self.le.classes_))
            total_weight = 0
            model_names = ['xgb', 'random_forest', 'lstm', 'cnn'] # 與 all_probs 的順序保持一致
            
            for i, prob_array in enumerate(all_probs):
                if len(prob_array) != len(self.le.classes_):
                    logger.warning(f"模型 {model_names[i]} 輸出長度不符，跳過。")
                    continue
                
                weight = self.model_weights.get(model_names[i], 0)
                final_weighted_probs += prob_array * weight
                total_weight += weight
            
            if total_weight == 0:
                logger.warning("加權總和為零，回退到簡單統計。")
                counts = np.bincount(self.history, minlength=len(self.le.classes_))
                prediction_num = np.argmax(counts) if counts.sum() > 0 else 0
                confidence = counts[prediction_num] / len(self.history) if len(self.history) > 0 else 0.5
                return self.le.inverse_transform([prediction_num])[0], float(confidence), self.is_trained, False
            
            final_weighted_probs /= total_weight
            
            final_prediction_num = np.argmax(final_weighted_probs)
            final_confidence = final_weighted_probs[final_prediction_num]
            
            return self.le.inverse_transform([final_prediction_num])[0], float(final_confidence), self.is_trained, False
            
        except Exception as e:
            logger.error(f"預測錯誤或回退錯誤: {e}")
            # 無法進行複雜預測時，嘗試回退到簡單統計
            if not self.history:
                return "庄", 0.5, False, False
                
            counts = np.bincount(self.history, minlength=len(self.le.classes_))
            prediction_num = np.argmax(counts) if counts.sum() > 0 else 0
            confidence = counts[prediction_num] / len(self.history) if len(self.history) > 0 else 0.5
            return self.le.inverse_transform([prediction_num])[0], float(confidence), self.is_trained, False

# 建立模型實例
model = AdvancedBaccaratModel()

@app.route('/')
def home():
    return jsonify({"message": "高級百家乐AI預測服務已啟動！", "status": "online"})

@app.route('/predict', methods=['POST', 'OPTIONS'])
def predict_baccarat():
    if request.method == 'OPTIONS':
        return jsonify({"message": "CORS preflight successful"})
        
    try:
        data = request.get_json()
        if not data or 'history' not in data or not isinstance(data['history'], list):
            return jsonify({"error": "請提供有效的 'history' 列表"}), 400
            
        game_history = data['history']
        valid_labels = set(model.le.classes_) # 獲取有效的標籤集合
        
        # 驗證歷史數據中的每個元素是否有效
        if not all(item in valid_labels for item in game_history):
            invalid_items = [item for item in game_history if item not in valid_labels]
            return jsonify({"error": f"歷史數據中包含無效標籤：{invalid_items}。有效標籤為：庄, 閒, 和"}), 400

        logger.info(f"收到預測請求，歷史長度: {len(game_history)}")
        
        model.update_history(game_history)
        
        prediction, confidence, is_trained, is_training = model.predict()
        
        return jsonify({
            "success": True,
            "prediction": prediction,
            "confidence": confidence,
            "is_trained": is_trained,
            "is_training": is_training,
            "history_length": len(model.history)
        })
        
    except Exception as e:
        logger.error(f"預測API錯誤: {e}")
        return jsonify({"error": f"服務器內部錯誤: {str(e)}", "success": False}), 500

@app.route('/retrain', methods=['POST', 'OPTIONS'])
def retrain_models():
    if request.method == 'OPTIONS':
        return jsonify({"message": "CORS preflight successful"})
        
    try:
        data = request.get_json()
        game_history = data.get('current_history', []) if data else []

        if not isinstance(game_history, list):
            return jsonify({"error": "請提供有效的 'current_history' 列表"}), 400

        valid_labels = set(model.le.classes_)
        if not all(item in valid_labels for item in game_history):
            invalid_items = [item for item in game_history if item not in valid_labels]
            return jsonify({"error": f"訓練數據中包含無效標籤：{invalid_items}。有效標籤為：庄, 閒, 和"}), 400
        
        logger.info(f"收到訓練請求，數據長度: {len(game_history)}")
        
        train_status = model.train_models_with_history(game_history)
        
        return jsonify({
            "success": True,
            "message": train_status,
            "is_trained": model.is_trained
        })
        
    except Exception as e:
        logger.error(f"訓練API錯誤: {e}")
        return jsonify({"error": f"服務器內部錯誤: {str(e)}", "success": False}), 500

@app.route('/status', methods=['GET'])
def get_status():
    return jsonify({
        "is_trained": model.is_trained,
        "is_training": model.is_training,
        "history_length": len(model.history),
        "window_size": model.window_size
    })

if __name__ == '__main__':
    logger.info("啟動百家乐AI服務...")
    app.run(host='0.0.0.0', port=5000, debug=False)  # 生產環境應設置為 debug=False

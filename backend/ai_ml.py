import pandas as pd
import joblib
import sys
import json
import re
import random 
from collections import defaultdict 
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB, GaussianNB
from sklearn.pipeline import Pipeline
# --- Imports for recommendation model AND health risk ---
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, IsolationForest
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, mean_squared_error, accuracy_score, confusion_matrix, r2_score, mean_absolute_error
# --- Imports for Clustering and Linear Regression ---
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier
# --- Imports for Time-Series Forecasting ---
try:
    from prophet import Prophet
except ImportError:
    print(json.dumps({"error": "Prophet library not found. Please run 'pip install prophet'"}))
    sys.exit(1)
import logging
# --- Import for Pathfinding ---
try:
    import networkx as nx
except ImportError:
    print(json.dumps({"error": "NetworkX library not found. Please run 'pip install networkx'"}))
    sys.exit(1)

# Suppress STAN logging
logging.getLogger('cmdstanpy').setLevel(logging.WARNING)


# ===============================================
# === EMERGENCY ALERT CLASSIFIER (Unaltered) ===
# ===============================================

def train_and_save_model(csv_path='911_calls.csv', model_output_path='emergency_classifier.joblib'):
    """
    Loads the 911 calls CSV, processes the data, trains a classifier,
    and saves it to a file using joblib.
    """
    print(f"Starting model training with data from {csv_path}...")
    try:
        df = pd.read_csv(csv_path)
        df = df.dropna(subset=['title'])
        def map_category(title):
            title_lower = title.lower()
            if 'fire:' in title_lower: return 'fire'
            if 'traffic:' in title_lower: return 'accident'
            if 'ems:' in title_lower:
                if any(keyword in title_lower for keyword in ['cardiac', 'chest pain', 'heart', 'cpr']): return 'cardiac_issue'
                if any(keyword in title_lower for keyword in ['accident', 'mva', 'vehicle']): return 'accident'
                return 'medical_emergency'
            return 'other'
        df['category'] = df['title'].apply(map_category)
        df_model = df[df['category'] != 'other'][['title', 'category']]
        if df_model.empty:
            print("Error: No data to train on after filtering.")
            return
        print(f"Data processed. Training on {len(df_model)} samples.")
        X = df_model['title']
        y = df_model['category']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(stop_words='english')),
            ('nb', MultinomialNB())
        ])
        print("Fitting pipeline...")
        pipeline.fit(X_train, y_train)
        
        y_pred = pipeline.predict(X_test)
        print("\n--- Model: Multinomial Naive Bayes (Alert Classifier) ---")
        print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
        print("Classification Report:\n", classification_report(y_test, y_pred))
        print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
        print("-" * 50 + "\n")
        
        joblib.dump(pipeline, model_output_path)
        print(f"Model successfully saved to {model_output_path}")
    except FileNotFoundError:
        print(f"Error: The file {csv_path} was not found.")
    except Exception as e:
        print(f"An error occurred during training: {e}")

def get_priority(category):
    if category in ['cardiac_issue', 'accident', 'fire']: return 'High'
    if category == 'medical_emergency': return 'Medium'
    return 'Low'

def predict_emergency(text_input, model_path='emergency_classifier.joblib'):
    try:
        model = joblib.load(model_path)
        predicted_category = model.predict([text_input])[0]
        priority = get_priority(predicted_category)
        return {
            "type": predicted_category,
            "priority": priority,
            "original_message": text_input
        }
    except FileNotFoundError:
        return {"error": "Model file (emergency_classifier.joblib) not found. Please train the model first."}
    except Exception as e:
        return {"error": f"An error occurred during prediction: {e}"}

# ===============================================
# === DONOR COMPATIBILITY (Unaltered) ===
# ===============================================

def train_compatibility_model(csv_path='compatibility_data.csv', model_output_path='compatibility_model.joblib'):
    """ Trains a Logistic Regression model for donor-receiver compatibility. """
    print(f"Starting compatibility model training with data from {csv_path}...")
    try:
        df = pd.read_csv(csv_path)
        df = df.dropna()
        if 'is_compatible' not in df.columns:
            print(f"Error: Target column 'is_compatible' not found in {csv_path}.")
            return
        X = df.drop('is_compatible', axis=1)
        y = df['is_compatible']
        categorical_features = ['receiver_blood_type', 'receiver_gender', 'donor_blood_type', 'donor_gender', 'organ_type']
        numerical_features = ['receiver_age', 'donor_age', 'location_distance']
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
            ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ])
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numerical_features),
                ('cat', categorical_transformer, categorical_features)
            ])
        
        clf = Pipeline(steps=[('preprocessor', preprocessor),
                            ('classifier', LogisticRegression(random_state=42, class_weight='balanced'))])
            
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        print("Fitting compatibility pipeline...")
        clf.fit(X_train, y_train)
        
        y_pred = clf.predict(X_test)
        target_names = ['Not Compatible (0)', 'Compatible (1)']
        print("\n--- Model: Logistic Regression (Donor Compatibility) ---")
        print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
        print("Classification Report:\n", classification_report(y_test, y_pred, target_names=target_names))
        print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
        print("-" * 50 + "\n")

        joblib.dump(clf, model_output_path)
        print(f"Model successfully saved to {model_output_path}")
    except FileNotFoundError:
        print(f"Error: The file {csv_path} was not found. Please create it first.")
    except Exception as e:
        print(f"An error occurred during compatibility training: {e}")

def predict_compatibility(input_data_dict, model_path='compatibility_model.joblib'):
    try:
        model = joblib.load(model_path)
        input_df = pd.DataFrame([input_data_dict])
        probability = model.predict_proba(input_df)[0][1]
        return {
            "probability": probability
        }
    except FileNotFoundError:
        return {"error": "Model file (compatibility_model.joblib) not found. Please train the model first."}
    except Exception as e:
        return {"error": f"An error occurred during compatibility prediction: {e}"}

# ===============================================
# === HOSPITAL RECOMMENDATION (Unaltered) ===
# ===============================================

def train_recommendation_model(csv_path='hospital_data.csv', model_output_path='hospital_recommendation_model.joblib'):
    print(f"Starting recommendation model training with data from {csv_path}...")
    
    try:
        df = pd.read_csv(csv_path)
        df = df.dropna()
        
        if 'is_best_choice' not in df.columns:
            print(f"Error: Target column 'is_best_choice' not found in {csv_path}.")
            return

        X = df.drop('is_best_choice', axis=1)
        y = df['is_best_choice']
        
        categorical_features = ['emergency_type']
        numerical_features = ['distance_km', 'traffic_level', 'hospital_rating']
        
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
            ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ])
        
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numerical_features),
                ('cat', categorical_transformer, categorical_features)
            ])
        
        clf = Pipeline(steps=[('preprocessor', preprocessor),
                            ('classifier', RandomForestClassifier(random_state=42))])
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        print("Fitting recommendation pipeline...")
        clf.fit(X_train, y_train)
        
        y_pred = clf.predict(X_test)
        target_names = ['Not Best (0)', 'Best Choice (1)']
        print("\n--- Model: RandomForestClassifier (Hospital Reco) ---")
        print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
        print("Classification Report:\n", classification_report(y_test, y_pred, target_names=target_names))
        print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
        print("-" * 50 + "\n")
        
        joblib.dump(clf, model_output_path)
        print(f"Model successfully saved to {model_output_path}")
        
    except FileNotFoundError:
        print(f"Error: The file {csv_path} was not found. Please create it first.")
    except Exception as e:
        print(f"An error occurred during recommendation training: {e}")

def predict_hospital_recommendation(input_data_json, model_path='hospital_recommendation_model.joblib'):
    try:
        model = joblib.load(model_path)
        
        input_data = json.loads(input_data_json)
        if not isinstance(input_data, list) or len(input_data) == 0:
            return {"error": "Input must be a non-empty list of hospitals."}

        input_df = pd.DataFrame(input_data)
        
        probabilities = model.predict_proba(input_df)
        best_choice_probs = probabilities[:, 1]
        best_hospital_index = np.argmax(best_choice_probs)
        best_hospital = input_data[best_hospital_index]
        
        distance = best_hospital.get('distance_km', 10)
        traffic = best_hospital.get('traffic_level', 3)
        mock_eta = (distance * 2) + (distance * traffic * 0.5)
        best_hospital['eta'] = round(mock_eta, 0)
        
        return best_hospital
        
    except FileNotFoundError:
        return {"error": "Model file (hospital_recommendation_model.joblib) not found. Please train the model first."}
    except Exception as e:
        return {"error": f"An error occurred during recommendation prediction: {e}"}

# ===============================================
# === HEALTH RISK PREDICTION MODEL (Unaltered) ===
# ===============================================

def train_health_risk_model(csv_path='health_risk_data.csv', model_output_path='health_risk_model.joblib'):
    print(f"Starting health risk model training with data from {csv_path}...")
    
    try:
        df = pd.read_csv(csv_path)
        processed_df = pd.DataFrame()
        processed_df['age'] = df['Age']
        processed_df['bmi'] = df['BMI']
        processed_df['heart_rate'] = df['Heart Rate']
        processed_df['has_condition'] = df['Diabetes']
        processed_df['lifestyle_factor'] = df['Diet']
        processed_df['risk_level'] = df['Heart Attack Risk']
        
        try:
            processed_df['blood_pressure'] = df['Blood Pressure'].apply(lambda x: int(x.split('/')[0]))
        except Exception as e:
            print(f"Warning: Could not parse 'Blood Pressure' column. Error: {e}. Skipping this feature.")

        numerical_features = ['age', 'bmi', 'blood_pressure', 'heart_rate', 'has_condition']
        categorical_features = ['lifestyle_factor'] 

        if 'blood_pressure' not in processed_df.columns:
            numerical_features.remove('blood_pressure')

        all_features = numerical_features + categorical_features
        processed_df = processed_df.dropna(subset=all_features + ['risk_level'])
        
        if 'risk_level' not in processed_df.columns:
            print(f"Error: Target column 'Heart Attack Risk' (renamed to 'risk_level') not found or is empty after processing.")
            return
            
        if processed_df.empty:
            print("Error: No data remaining after processing and cleaning. Check your CSV.")
            return

        X = processed_df[all_features]
        y = processed_df['risk_level']

        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
            ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ])
        
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numerical_features),
                ('cat', categorical_transformer, categorical_features)
            ])
        
        clf = Pipeline(steps=[('preprocessor', preprocessor),
                            ('classifier', LogisticRegression(random_state=42, multi_class='auto', class_weight='balanced'))])
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        print("Fitting health risk pipeline...")
        clf.fit(X_train, y_train)
        
        y_pred = clf.predict(X_test)
        target_names = ['Low Risk (0)', 'High Risk (1)']
        print("\n--- Model: Logistic Regression (Health Risk) ---")
        print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
        print("Classification Report:\n", classification_report(y_test, y_pred, target_names=target_names))
        print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
        print("-" * 50 + "\n")
        
        joblib.dump(clf, model_output_path)
        print(f"Model successfully saved to {model_output_path}")
        
    except FileNotFoundError:
        print(f"Error: The file {csv_path} was not found. Please download it and name it 'health_risk_data.csv'.")
    except KeyError as e:
        print(f"Error: A required column is missing from your CSV file: {e}. Please check the file.")
    except Exception as e:
        print(f"An error occurred during health risk training: {e}")

def predict_health_risk(input_data_dict, model_path='health_risk_model.joblib'):
    try:
        model = joblib.load(model_path)
        input_df = pd.DataFrame([input_data_dict])
        prediction = model.predict(input_df)[0]
        risk_map = {0: 'Low', 1: 'High'}
        risk_level = risk_map.get(prediction, 'Unknown')
        return {
            "risk_level": risk_level,
            "risk_value": int(prediction)
        }
    except FileNotFoundError:
        return {"error": "Model file (health_risk_model.joblib) not found. Please train the model first."}
    except Exception as e:
        return {"error": f"An error occurred during health risk prediction: {e}. Check input features."}

# ===============================================
# === USER ACTIVITY CLUSTERING (Unaltered) ===
# ===============================================

def train_activity_cluster_model(csv_path='user_activity_data.csv', model_output_path='activity_cluster_model.joblib'):
    print(f"Starting activity cluster model training with data from {csv_path}...")
    try:
        df = pd.read_csv(csv_path)
        features = ['sos_usage', 'donations_made', 'health_logs']
        if not all(col in df.columns for col in features):
            print(f"Error: CSV must contain all of these columns: {features}")
            return
        df_features = df[features].dropna()
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('kmeans', KMeans(n_clusters=3, random_state=42, n_init=10))
        ])
        print("Fitting K-Means clustering pipeline...")
        pipeline.fit(df_features)
        
        print("\n--- Model: K-Means (Activity Cluster) ---")
        inertia = pipeline.named_steps['kmeans'].inertia_
        centers = pipeline.named_steps['kmeans'].cluster_centers_
        print(f"Inertia (Sum of squared distances): {inertia:.4f}")
        print(f"Cluster Centers (Scaled):\n{centers}")
        print("-" * 50 + "\n")
        
        joblib.dump(pipeline, model_output_path)
        print(f"Activity cluster model successfully saved to {model_output_path}")
    except FileNotFoundError:
        print(f"Error: The file {csv_path} was not found. Please create it first.")
    except Exception as e:
        print(f"An error occurred during cluster training: {e}")

def predict_activity_cluster(input_data_dict, model_path='activity_cluster_model.joblib'):
    try:
        model = joblib.load(model_path)
        cluster_map = {0: "Inactive", 1: "Active", 2: "Moderate"}
        input_df = pd.DataFrame([input_data_dict])
        features = ['sos_usage', 'donations_made', 'health_logs']
        input_df = input_df[features]
        prediction = model.predict(input_df)[0]
        cluster_label = cluster_map.get(prediction, "Unknown")
        return {
            "cluster_label": cluster_label,
            "cluster_id": int(prediction)
        }
    except FileNotFoundError:
        return {"error": "Model file (activity_cluster_model.joblib) not found. Please train the model first."}
    except Exception as e:
        return {"error": f"An error occurred during cluster prediction: {e}"}

# ===============================================
# === BEHAVIOR FORECAST (Unaltered) ===
# ===============================================

def train_behavior_forecast_model(csv_path='user_forecast_data.csv', model_output_path='behavior_forecast_model.joblib'):
    print(f"Starting behavior forecast model training with data from {csv_path}...")
    try:
        df = pd.read_csv(csv_path)
        features = ['past_donations']
        target = 'future_donations'
        if not all(col in df.columns for col in features + [target]):
            print(f"Error: CSV must contain all of these columns: {features + [target]}")
            return
        df_model = df.dropna(subset=features + [target])
        X = df_model[features]
        y = df_model[target]
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        model = LinearRegression()
        print("Fitting Linear Regression forecast model...")
        model.fit(X_train, y_train)
        
        y_pred = model.predict(X_test)
        print("\n--- Model: Linear Regression (Behavior Forecast) ---")
        print(f"R-squared (R2): {r2_score(y_test, y_pred):.4f}")
        print(f"Mean Absolute Error (MAE): {mean_absolute_error(y_test, y_pred):.4f}")
        print(f"Root Mean Squared Error (RMSE): {np.sqrt(mean_squared_error(y_test, y_pred)):.4f}")
        print("-" * 50 + "\n")
        
        joblib.dump(model, model_output_path)
        print(f"Behavior forecast model successfully saved to {model_output_path}")
    except FileNotFoundError:
        print(f"Error: The file {csv_path} was not found. Please create it first.")
    except Exception as e:
        print(f"An error occurred during forecast training: {e}")

def predict_behavior_forecast(input_data_dict, model_path='behavior_forecast_model.joblib'):
    try:
        model = joblib.load(model_path)
        input_df = pd.DataFrame([input_data_dict])
        features = ['past_donations']
        input_df = input_df[features]
        prediction = model.predict(input_df)[0]
        predicted_value = max(0, round(prediction))
        return {
            "forecasted_donations_next_period": int(predicted_value)
        }
    except FileNotFoundError:
        return {"error": "Model file (behavior_forecast_model.joblib) not found. Please train the model first."}
    except Exception as e:
        return {"error": f"An error occurred during forecast prediction: {e}"}

# ===============================================
# === EMERGENCY HOTSPOT CLUSTERING (Unaltered) ===
# ===============================================

def train_emergency_hotspot_model(csv_path='emergency_hotspot_data.csv', model_output_path='emergency_hotspot_model.joblib'):
    print(f"Starting emergency hotspot model training with data from {csv_path}...")
    try:
        df = pd.read_csv(csv_path)
        
        try:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df['hour_of_day'] = df['timestamp'].dt.hour
        except Exception as e:
            print(f"Warning: Could not parse 'timestamp'. Using random hour. Error: {e}")
            df['hour_of_day'] = np.random.randint(0, 24, df.shape[0])
            
        df = df.dropna(subset=['lat', 'lng', 'emergency_type', 'severity', 'hour_of_day'])

        numerical_features = ['lat', 'lng', 'hour_of_day']
        categorical_features = ['emergency_type', 'severity']
        
        if df.empty:
            print("Error: No data to train on after processing.")
            return

        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
            ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ])
        
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numerical_features),
                ('cat', categorical_transformer, categorical_features)
            ])
        
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('kmeans', KMeans(n_clusters=3, random_state=42, n_init=10))
        ])
        
        print("Fitting K-Means hotspot pipeline...")
        pipeline.fit(df)
        
        print("\n--- Model: K-Means (Hotspot Cluster) ---")
        inertia = pipeline.named_steps['kmeans'].inertia_
        centers = pipeline.named_steps['kmeans'].cluster_centers_
        print(f"Inertia (Sum of squared distances): {inertia:.4f}")
        print("-" * 50 + "\n")
        
        joblib.dump(pipeline, model_output_path)
        print(f"Emergency hotspot model successfully saved to {model_output_path}")

    except FileNotFoundError:
        print(f"Error: The file {csv_path} was not found. Please create it first.")
    except Exception as e:
        print(f"An error occurred during hotspot training: {e}")

def predict_emergency_hotspots(input_data_json, model_path='emergency_hotspot_model.joblib'):
    try:
        model = joblib.load(model_path)
        input_data = json.loads(input_data_json)
        
        if not isinstance(input_data, list) or len(input_data) == 0:
            return {"error": "Input must be a non-empty list of emergencies."}

        df = pd.DataFrame(input_data)
        
        try:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df['hour_of_day'] = df['timestamp'].dt.hour
        except Exception as e:
            df['hour_of_day'] = np.random.randint(0, 24, df.shape[0])

        predictions = model.predict(df)
        
        cluster_map = {0: "High-Density Zone", 1: "Medium-Density Zone", 2: "Low-Density Zone"}
        
        df['cluster_label'] = [cluster_map.get(p, "Unknown") for p in predictions]
        df['cluster_id'] = predictions

        if 'timestamp' in df.columns:
            df['timestamp'] = df['timestamp'].astype(str)

        return df.to_dict('records')
        
    except FileNotFoundError:
        return {"error": "Model file (emergency_hotspot_model.joblib) not found. Please train the model first."}
    except Exception as e:
        return {"error": f"An error occurred during hotspot prediction: {e}"}
# ===============================================
# === DISEASE OUTBREAK FORECAST (Unaltered - Gov) ===
# ===============================================
def train_outbreak_forecast_model(csv_path='outbreak_data.csv', model_output_path='outbreak_forecast_models.joblib'):
    """
    Trains multiple Prophet models, one for each disease/region pair.
    """
    print(f"Starting outbreak forecast model training with data from {csv_path}...")
    try:
        df = pd.read_csv(csv_path)
        
        required_cols = ['date', 'disease_name', 'region', 'cases']
        if not all(col in df.columns for col in required_cols):
            print(f"Error: CSV must contain all of these columns: {required_cols}")
            return
            
        df['date'] = pd.to_datetime(df['date'])
        df = df.rename(columns={'date': 'ds', 'cases': 'y'})
        
        models = {}
        
        for (disease, region), group_df in df.groupby(['disease_name', 'region']):
            if len(group_df) < 2: 
                print(f"Skipping {disease} in {region}: not enough data points.")
                continue
                
            print(f"Training model for: {disease} in {region}...")
            
            m = Prophet(yearly_seasonality=False, weekly_seasonality=True, daily_seasonality=False)
            m.fit(group_df[['ds', 'y']])
            
            models[(disease, region)] = m
            
        if not models:
            print("No models were trained. Check your data.")
            return
        
        print("\n--- Model: Prophet (Time-Series) ---")
        print(f"Successfully trained and saved {len(models)} model(s).")
        print("Models trained for combinations:")
        for key in models.keys():
            print(f"- {key[0]} in {key[1]}")
        print("-" * 50 + "\n")

        joblib.dump(models, model_output_path)
        print(f"Outbreak forecast models dictionary successfully saved to {model_output_path}")

    except FileNotFoundError:
        print(f"Error: The file {csv_path} was not found. Please create it first.")
    except Exception as e:
        print(f"An error occurred during outbreak forecast training: {e}")

def predict_outbreak_forecast(input_data_dict, model_path='outbreak_forecast_models.joblib'):
    """
    Predicts the future cases for a specific disease and region.
    """
    try:
        models = joblib.load(model_path)
        
        disease = input_data_dict.get('disease_name')
        region = input_data_dict.get('region')
        days = int(input_data_dict.get('days_to_predict', 30))
        
        key = (disease, region)
        
        if key not in models:
            return {"error": f"No forecast model found for {disease} in {region}. Please train the model."}
            
        m = models[key]
        future = m.make_future_dataframe(periods=days)
        forecast = m.predict(future)
        
        results = []
        forecast_data = forecast.tail(days)
        
        for index, row in forecast_data.iterrows():
            results.append({
                "date": row['ds'].strftime('%Y-%m-%d'),
                "predicted_cases": round(max(0, row['yhat'])),
                "confidence_low": round(max(0, row['yhat_lower'])),
                "confidence_high": round(max(0, row['yhat_upper']))
            })
            
        return {
            "disease_name": disease,
            "region": region,
            "forecast": results
        }
        
    except FileNotFoundError:
        return {"error": "Model file (outbreak_forecast_models.joblib) not found. Please train the model first."}
    except Exception as e:
        return {"error": f"An error occurred during outbreak forecast prediction: {e}"}

# ===============================================
# === EMERGENCY SEVERITY PREDICTION (Unaltered - Gov) ===
# ===============================================

def train_severity_model(csv_path='emergency_severity_data.csv', model_output_path='emergency_severity_model.joblib'):
    """
    Trains a Random Forest model to predict emergency severity.
    """
    print(f"Starting emergency severity model training with data from {csv_path}...")
    try:
        df = pd.read_csv(csv_path)
        
        target = 'severity'
        numerical_features = ['population_density', 'avg_response_time_min']
        categorical_features = ['emergency_type', 'region']
        
        required_cols = numerical_features + categorical_features + [target]
        if not all(col in df.columns for col in required_cols):
            print(f"Error: CSV must contain all of these columns: {required_cols}")
            return
            
        df = df.dropna(subset=required_cols)
        if df.empty:
            print("Error: No data to train on after cleaning.")
            return

        X = df.drop(target, axis=1)
        y = df[target]
        
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
            ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ])
        
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numerical_features),
                ('cat', categorical_transformer, categorical_features)
            ])
        
        clf = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', RandomForestClassifier(random_state=42, class_weight='balanced'))
        ])
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        print("Fitting severity prediction pipeline...")
        clf.fit(X_train, y_train)
        
        y_pred = clf.predict(X_test)
        print("\n--- Model: RandomForestClassifier (Severity) ---")
        print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
        print("Classification Report:\n", classification_report(y_test, y_pred))
        print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
        print("-" * 50 + "\n")
        
        joblib.dump(clf, model_output_path)
        print(f"Emergency severity model successfully saved to {model_output_path}")

    except FileNotFoundError:
        print(f"Error: The file {csv_path} was not found. Please create it first.")
    except Exception as e:
        print(f"An error occurred during severity model training: {e}")

def predict_severity(input_data_dict, model_path='emergency_severity_model.joblib'):
    try:
        model = joblib.load(model_path)
        
        input_df = pd.DataFrame([input_data_dict])
        
        prediction = model.predict(input_df)[0]
        
        return {
            "predicted_severity": str(prediction)
        }
        
    except FileNotFoundError:
        return {"error": "Model file (emergency_severity_model.joblib) not found. Please train the model first."}
    except Exception as e:
        return {"error": f"An error occurred during severity prediction: {e}"}

# ===============================================
# === DONOR/ORGAN AVAILABILITY (Unaltered - Gov) ===
# ===============================================

def train_availability_model(csv_path='donor_availability_data.csv', model_output_path='donor_availability_model.joblib'):
    print(f"Starting donor availability model training with data from {csv_path}...")
    try:
        df = pd.read_csv(csv_path)
        
        target = 'future_availability_score'
        numerical_features = ['month', 'donation_frequency', 'hospital_stock_level']
        categorical_features = ['region', 'resource_type']
        
        required_cols = numerical_features + categorical_features + [target]
        if not all(col in df.columns for col in required_cols):
            print(f"Error: CSV must contain all of these columns: {required_cols}")
            return
            
        df = df.dropna(subset=required_cols)
        if df.empty:
            print("Error: No data to train on after cleaning.")
            return

        X = df.drop(target, axis=1)
        y = df[target]
        
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
            ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ])
        
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numerical_features),
                ('cat', categorical_transformer, categorical_features)
            ])
        
        reg = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('regressor', RandomForestRegressor(random_state=42, n_estimators=100))
        ])
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        print("Fitting availability prediction pipeline...")
        reg.fit(X_train, y_train)
        
        y_pred = reg.predict(X_test)
        print("\n--- Model: RandomForestRegressor (Availability) ---")
        print(f"R-squared (R2): {r2_score(y_test, y_pred):.4f}")
        print(f"Mean Absolute Error (MAE): {mean_absolute_error(y_test, y_pred):.4f}")
        print(f"Root Mean Squared Error (RMSE): {np.sqrt(mean_squared_error(y_test, y_pred)):.4f}")
        print("-" * 50 + "\n")
        
        joblib.dump(reg, model_output_path)
        print(f"Donor availability model successfully saved to {model_output_path}")

    except FileNotFoundError:
        print(f"Error: The file {csv_path} was not found. Please create it first.")
    except Exception as e:
        print(f"An error occurred during availability model training: {e}")

def predict_availability(input_data_dict, model_path='donor_availability_model.joblib'):
    try:
        model = joblib.load(model_path)
        
        input_df = pd.DataFrame([input_data_dict])
        
        prediction = model.predict(input_df)[0]
        
        predicted_score = max(0, min(100, round(prediction, 2)))
        
        return {
            "predicted_availability_score": predicted_score
        }
        
    except FileNotFoundError:
        return {"error": "Model file (donor_availability_model.joblib) not found. Please train the model first."}
    except Exception as e:
        return {"error": f"An error occurred during availability prediction: {e}"}

# ===============================================
# === RESOURCE ALLOCATION (Unaltered - Gov) ===
# ===============================================

def _get_discretized_state(emergency_count, capacity_percent):
    if emergency_count <= 3:
        emerg_level = "Low"
    elif emergency_count <= 7:
        emerg_level = "Medium"
    else:
        emerg_level = "High"
        
    if capacity_percent <= 30:
        cap_level = "Low"
    elif capacity_percent <= 70:
        cap_level = "Medium"
    else:
        cap_level = "High"
        
    return (emerg_level, cap_level)

def _get_reward(state, action):
    emerg_level, cap_level = state
    
    if emerg_level == "Low":
        if action == 0: return 20
        if action == 1: return -10
        if action == 2: return -20
    elif emerg_level == "Medium":
        if action == 0: return -30
        if action == 1: return 20
        if action == 2: return -10
    elif emerg_level == "High":
        if action == 0: return -50
        if action == 1: return -30
        if action == 2: return 20
    
    return -1

def train_allocation_model(model_output_path='allocation_q_table.joblib'):
    print("Starting resource allocation model training (Q-Learning)...")
    
    states_emerg = ["Low", "Medium", "High"]
    states_cap = ["Low", "Medium", "High"]
    actions = [0, 1, 2] # 0: Send 1, 1: Send 2, 2: Send 3
    
    q_table = defaultdict(lambda: np.zeros(len(actions)))
    
    alpha = 0.1
    gamma = 0.9
    epsilon = 0.1
    n_episodes = 10000
    
    print(f"Running {n_episodes} training simulations...")

    for i in range(n_episodes):
        emerg_count = random.randint(0, 10)
        cap_percent = random.randint(0, 100)
        state = _get_discretized_state(emerg_count, cap_percent)
        
        if random.uniform(0, 1) < epsilon:
            action = random.choice(actions)
        else:
            action = np.argmax(q_table[state])
            
        reward = _get_reward(state, action)
        
        next_emerg_count = random.randint(0, 10)
        next_cap_percent = random.randint(0, 100)
        next_state = _get_discretized_state(next_emerg_count, next_cap_percent)
        
        old_value = q_table[state][action]
        next_max = np.max(q_table[next_state])
        
        new_value = (1 - alpha) * old_value + alpha * (reward + gamma * next_max)
        q_table[state][action] = new_value

    print("Q-Learning training complete.")
    
    print("\n--- Model: Q-Learning (Allocation) ---")
    print(f"Trained Q-Table with {len(q_table)} states.")
    print("Sample of Learned Q-Table (State: [Action 0, Action 1, Action 2]):")
    for i, (state, actions) in enumerate(q_table.items()):
        if i >= 5: 
            break
        print(f"  {state}: {actions}")
    print("-" * 50 + "\n")
    
    joblib.dump(dict(q_table), model_output_path)
    print(f"Allocation Q-Table successfully saved to {model_output_path}")

def predict_allocation(input_data_dict, model_path='allocation_q_table.joblib'):
    try:
        q_table = joblib.load(model_path)
        
        emerg_count = int(input_data_dict.get('emergency_count'))
        cap_percent = int(input_data_dict.get('hospital_capacity_percent'))
        
        state = _get_discretized_state(emerg_count, cap_percent)
        
        if state not in q_table:
            action_id = 0
        else:
            action_id = np.argmax(q_table[state])
            
        action_map = {0: "Send 1 Ambulance", 1: "Send 2 Ambulances", 2: "Send 3 Ambulances"}
        
        return {
            "optimal_action": action_map.get(action_id, "Unknown Action"),
            "action_id": int(action_id)
        }
        
    except FileNotFoundError:
        return {"error": "Model file (allocation_q_table.joblib) not found. Please train the model first."}
    except Exception as e:
        return {"error": f"An error occurred during allocation prediction: {e}"}

# ===============================================
# === POLICY & PERFORMANCE (Unaltered - Gov) ===
# ===============================================

def train_policy_segmentation_model(csv_path='policy_data.csv', model_output_path='policy_segmentation_model.joblib'):
    print(f"Starting policy segmentation model training with data from {csv_path}...")
    try:
        df = pd.read_csv(csv_path)
        
        features = ['emergency_rate', 'avg_response_time', 'hospital_bed_occupancy']
        if not all(col in df.columns for col in features):
            print(f"Error: CSV must contain all of these columns: {features}")
            return
            
        df_features = df[features].dropna()
        if df_features.empty:
            print("Error: No data to train on after cleaning.")
            return

        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('kmeans', KMeans(n_clusters=3, random_state=42, n_init=10))
        ])
        
        print("Fitting K-Means policy segmentation pipeline...")
        pipeline.fit(df_features)
        
        print("\n--- Model: K-Means (Policy Segmentation) ---")
        inertia = pipeline.named_steps['kmeans'].inertia_
        centers = pipeline.named_steps['kmeans'].cluster_centers_
        print(f"Inertia (Sum of squared distances): {inertia:.4f}")
        print(f"Cluster Centers (Scaled):\n{centers}")
        print("-" * 50 + "\n")
        
        joblib.dump(pipeline, model_output_path)
        print(f"Policy segmentation model successfully saved to {model_output_path}")

    except FileNotFoundError:
        print(f"Error: The file {csv_path} was not found. Please create it first.")
    except Exception as e:
        print(f"An error occurred during segmentation training: {e}")

def predict_policy_segmentation(input_data_dict, model_path='policy_segmentation_model.joblib'):
    try:
        model = joblib.load(model_path)
        
        cluster_map = {0: "Well-Served Region", 1: "Critical-Priority Region", 2: "Stressed Region"}
        
        input_df = pd.DataFrame([input_data_dict])
        features = ['emergency_rate', 'avg_response_time', 'hospital_bed_occupancy']
        input_df = input_df[features]
        
        prediction = model.predict(input_df)[0]
        cluster_label = cluster_map.get(prediction, "Unknown Segment")
        
        return {
            "segment_label": cluster_label,
            "cluster_id": int(prediction)
        }
        
    except FileNotFoundError:
        return {"error": "Model file (policy_segmentation_model.joblib) not found. Please train the model first."}
    except Exception as e:
        return {"error": f"An error occurred during segmentation prediction: {e}"}

def train_healthcare_performance_model(csv_path='policy_data.csv', model_output_path='healthcare_performance_model.joblib'):
    print(f"Starting healthcare performance score model training with data from {csv_path}...")
    try:
        df = pd.read_csv(csv_path)
        
        target = 'health_outcome_score'
        features = ['emergency_rate', 'avg_response_time', 'hospital_bed_occupancy']
        
        required_cols = features + [target]
        if not all(col in df.columns for col in required_cols):
            print(f"Error: CSV must contain all of these columns: {required_cols}")
            return
            
        df = df.dropna(subset=required_cols)
        if df.empty:
            print("Error: No data to train on after cleaning.")
            return

        X = df[features]
        y = df[target]
        
        pipeline = Pipeline(steps=[
            ('scaler', StandardScaler()),
            ('regressor', LinearRegression())
        ])
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        print("Fitting performance score pipeline...")
        pipeline.fit(X_train, y_train)
        
        y_pred = pipeline.predict(X_test)
        print("\n--- Model: Linear Regression (Performance Score) ---")
        print(f"R-squared (R2): {r2_score(y_test, y_pred):.4f}")
        print(f"Mean Absolute Error (MAE): {mean_absolute_error(y_test, y_pred):.4f}")
        print(f"Root Mean Squared Error (RMSE): {np.sqrt(mean_squared_error(y_test, y_pred)):.4f}")
        print("-" * 50 + "\n")
        
        joblib.dump(pipeline, model_output_path)
        print(f"Healthcare performance model successfully saved to {model_output_path}")

    except FileNotFoundError:
        print(f"Error: The file {csv_path} was not found. Please create it first.")
    except Exception as e:
        print(f"An error occurred during performance model training: {e}")

def predict_healthcare_performance(input_data_dict, model_path='healthcare_performance_model.joblib'):
    try:
        model = joblib.load(model_path)
        
        input_df = pd.DataFrame([input_data_dict])
        features = ['emergency_rate', 'avg_response_time', 'hospital_bed_occupancy']
        input_df = input_df[features]
        
        prediction = model.predict(input_df)[0]
        
        score = max(0, min(100, round(prediction, 1)))
        
        return {
            "predicted_performance_score": score
        }
        
    except FileNotFoundError:
        return {"error": "Model file (healthcare_performance_model.joblib) not found. Please train the model first."}
    except Exception as e:
        return {"error": f"An error occurred during performance score prediction: {e}"}


# ===============================================
# === ANOMALY DETECTION (Unaltered - Gov) ===
# ===============================================

def train_anomaly_detection_model(csv_path='anomaly_data.csv', model_output_path='anomaly_detection_model.joblib'):
    print(f"Starting anomaly detection model training with data from {csv_path}...")
    try:
        df = pd.read_csv(csv_path)
        
        numerical_features = ['daily_emergency_count', 'hospital_admissions', 'disease_reports']
        categorical_features = ['region']
        
        required_cols = numerical_features + categorical_features
        if not all(col in df.columns for col in required_cols):
            print(f"Error: CSV must contain all of these columns: {required_cols}")
            return
            
        df = df.dropna(subset=required_cols)
        if df.empty:
            print("Error: No data to train on after cleaning.")
            return

        X = df[required_cols]
        
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
            ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ])
        
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numerical_features),
                ('cat', categorical_transformer, categorical_features)
            ])
        
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('anomaly_detector', IsolationForest(contamination='auto', random_state=42))
        ])
        
        print("Fitting anomaly detection pipeline...")
        pipeline.fit(X)
        
        print("\n--- Model: Isolation Forest (Anomaly Detection) ---")
        y_pred = pipeline.predict(X)
        anomalies = (y_pred == -1).sum()
        print(f"Total data points: {len(X)}")
        print(f"Detected anomalies in training data: {anomalies}")
        print("-" * 50 + "\n")
        
        joblib.dump(pipeline, model_output_path)
        print(f"Anomaly detection model successfully saved to {model_output_path}")

    except FileNotFoundError:
        print(f"Error: The file {csv_path} was not found. Please create it first.")
    except Exception as e:
        print(f"An error occurred during anomaly model training: {e}")

def predict_anomaly(input_data_dict, model_path='anomaly_detection_model.joblib'):
    try:
        model = joblib.load(model_path)
        
        input_df = pd.DataFrame([input_data_dict])
        
        prediction = model.predict(input_df)[0]
        
        is_anomaly = prediction == -1
        
        return {
            "is_anomaly": bool(is_anomaly),
            "message": "Unusual pattern detected!" if is_anomaly else "Data pattern appears normal."
        }
        
    except FileNotFoundError:
        return {"error": "Model file (anomaly_detection_model.joblib) not found. Please train the model first."}
    except Exception as e:
        return {"error": f"An error occurred during anomaly prediction: {e}"}

# ===============================================
# === HOSPITAL SEVERITY PREDICTION (Unaltered - Hosp) ===
# ===============================================

def train_hospital_severity_model(csv_path='hospital_severity_data.csv', model_output_path='hospital_severity_model.joblib'):
    print(f"Starting hospital severity model training with data from {csv_path}...")
    try:
        df = pd.read_csv(csv_path)
        
        target = 'severity'
        numerical_features = ['age', 'heart_rate', 'blood_pressure_systolic', 'distance_km']
        categorical_features = ['emergency_type']
        
        required_cols = numerical_features + categorical_features + [target]
        if not all(col in df.columns for col in required_cols):
            print(f"Error: CSV must contain all of these columns: {required_cols}")
            return
            
        df = df.dropna(subset=required_cols)
        if df.empty:
            print("Error: No data to train on after cleaning.")
            return

        X = df.drop(target, axis=1)
        y = df[target]
        
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
            ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ])
        
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numerical_features),
                ('cat', categorical_transformer, categorical_features)
            ])
        
        clf = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', RandomForestClassifier(random_state=42, class_weight='balanced'))
        ])
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        print("Fitting hospital severity prediction pipeline...")
        clf.fit(X_train, y_train)
        
        y_pred = clf.predict(X_test)
        print("\n--- Model: RandomForestClassifier (Hospital Severity) ---")
        print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
        print("Classification Report:\n", classification_report(y_test, y_pred))
        print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
        print("-" * 50 + "\n")
        
        joblib.dump(clf, model_output_path)
        print(f"Hospital severity model successfully saved to {model_output_path}")

    except FileNotFoundError:
        print(f"Error: The file {csv_path} was not found. Please create it first.")
    except Exception as e:
        print(f"An error occurred during hospital severity model training: {e}")

def predict_hospital_severity(input_data_dict, model_path='hospital_severity_model.joblib'):
    try:
        model = joblib.load(model_path)
        
        input_df = pd.DataFrame([input_data_dict])
        
        prediction = model.predict(input_df)[0]
        
        return {
            "predicted_severity": str(prediction)
        }
        
    except FileNotFoundError:
        return {"error": "Model file (hospital_severity_model.joblib) not found. Please train the model first."}
    except Exception as e:
        return {"error": f"An error occurred during hospital severity prediction: {e}"}

# ===============================================
# === AMBULANCE ETA & ROUTE (Unaltered - Hosp) ===
# ===============================================

def _get_city_graph():
    """Helper function to define the city map graph."""
    G = nx.Graph()
    edges = [
        ('Central City General', 'St. Jude Hospital', 8),
        ('Central City General', 'Mercy West', 12),
        ('Central City General', 'Downtown', 5),
        ('St. Jude Hospital', 'Downtown', 6),
        ('St. Jude Hospital', 'North Sector', 10),
        ('Mercy West', 'Downtown', 7),
        ('Mercy West', 'West Suburbs', 15),
        ('Downtown', 'North Sector', 9),
        ('Downtown', 'South Suburbs', 10),
        ('North Sector', 'North Suburbs', 14),
        ('South Suburbs', 'West Suburbs', 16),
    ]
    G.add_weighted_edges_from(edges)
    return G

def train_eta_model(csv_path='eta_data.csv', model_output_path='eta_model.joblib'):
    print(f"Starting ETA model training with data from {csv_path}...")
    try:
        df = pd.read_csv(csv_path)
        
        target = 'traffic_multiplier'
        numerical_features = ['hour']
        categorical_features = ['start_region', 'end_region']
        
        required_cols = numerical_features + categorical_features + [target]
        if not all(col in df.columns for col in required_cols):
            print(f"Error: CSV must contain all of these columns: {required_cols}")
            return
            
        df = df.dropna(subset=required_cols)
        if df.empty:
            print("Error: No data to train on after cleaning.")
            return

        X = df.drop(target, axis=1)
        y = df[target]
        
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median'))
        ])
        
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
            ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ])
        
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numerical_features),
                ('cat', categorical_transformer, categorical_features)
            ])
        
        reg = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('regressor', RandomForestRegressor(random_state=42, n_estimators=100))
        ])
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        print("Fitting ETA prediction pipeline...")
        reg.fit(X_train, y_train)
        
        y_pred = reg.predict(X_test)
        print("\n--- Model: RandomForestRegressor (ETA Traffic) ---")
        print(f"R-squared (R2): {r2_score(y_test, y_pred):.4f}")
        print(f"Mean Absolute Error (MAE): {mean_absolute_error(y_test, y_pred):.4f}")
        print(f"Root Mean Squared Error (RMSE): {np.sqrt(mean_squared_error(y_test, y_pred)):.4f}")
        print("-" * 50 + "\n")
        
        joblib.dump(reg, model_output_path)
        print(f"ETA model successfully saved to {model_output_path}")

    except FileNotFoundError:
        print(f"Error: The file {csv_path} was not found. Please create it first.")
    except Exception as e:
        print(f"An error occurred during ETA model training: {e}")

def predict_eta_route(input_data_dict, model_path='eta_model.joblib'):
    try:
        model = joblib.load(model_path)
        G = _get_city_graph()
        
        start_node = input_data_dict.get('start_node')
        end_node = input_data_dict.get('end_node')
        hour = int(input_data_dict.get('hour'))
        
        if start_node not in G or end_node not in G:
            return {"error": f"Invalid node. Must be one of: {list(G.nodes())}"}
        
        path = nx.dijkstra_path(G, source=start_node, target=end_node, weight='weight')
        base_time = nx.dijkstra_path_length(G, source=start_node, target=end_node, weight='weight')
        
        ml_input = pd.DataFrame([{'hour': hour, 'start_region': start_node, 'end_region': end_node}])
        traffic_multiplier = model.predict(ml_input)[0]
        
        final_eta = base_time * traffic_multiplier
        
        return {
            "route": path,
            "base_minutes": round(base_time, 2),
            "traffic_multiplier": round(traffic_multiplier, 2),
            "eta_minutes": round(final_eta, 2)
        }
        
    except FileNotFoundError:
        return {"error": "Model file (eta_model.joblib) not found. Please train the model first."}
    except nx.NetworkXNoPath:
        return {"error": f"No path found between {start_node} and {end_node}."}
    except Exception as e:
        return {"error": f"An error occurred during ETA prediction: {e}"}

# ===============================================
# === HOSPITAL BED FORECAST (Unaltered - Hosp) ===
# ===============================================

def train_bed_forecast_model(csv_path='hospital_resource_data.csv', model_output_path='bed_forecast_model.joblib'):
    print(f"Starting bed forecast model training with data from {csv_path}...")
    try:
        df = pd.read_csv(csv_path)
        
        target = 'next_week_bed_demand'
        numerical_features = ['emergency_count', 'disease_case_count', 'current_bed_occupancy']
        categorical_features = ['hospital_id']
        
        required_cols = numerical_features + categorical_features + [target]
        if not all(col in df.columns for col in required_cols):
            print(f"Error: CSV must contain all of these columns: {required_cols}")
            return
            
        df = df.dropna(subset=required_cols)
        if df.empty:
            print("Error: No data to train on after cleaning.")
            return

        X = df.drop(target, axis=1)
        y = df[target]
        
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='constant', fill_value=0)), 
            ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ])
        
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numerical_features),
                ('cat', categorical_transformer, categorical_features)
            ])
        
        reg = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('regressor', LinearRegression())
        ])
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        print("Fitting bed forecast pipeline...")
        reg.fit(X_train, y_train)
        
        y_pred = reg.predict(X_test)
        print("\n--- Model: Linear Regression (Bed Forecast) ---")
        print(f"R-squared (R2): {r2_score(y_test, y_pred):.4f}")
        print(f"Mean Absolute Error (MAE): {mean_absolute_error(y_test, y_pred):.4f}")
        print(f"Root Mean Squared Error (RMSE): {np.sqrt(mean_squared_error(y_test, y_pred)):.4f}")
        print("-" * 50 + "\n")
        
        joblib.dump(reg, model_output_path)
        print(f"Bed forecast model successfully saved to {model_output_path}")

    except FileNotFoundError:
        print(f"Error: The file {csv_path} was not found. Please create it first.")
    except Exception as e:
        print(f"An error occurred during bed forecast model training: {e}")

def predict_bed_forecast(input_data_dict, model_path='bed_forecast_model.joblib'):
    try:
        model = joblib.load(model_path)
        
        input_df = pd.DataFrame([input_data_dict])
        
        prediction = model.predict(input_df)[0]
        
        predicted_demand = max(0, round(prediction))
        
        return {
            "predicted_bed_demand": int(predicted_demand)
        }
        
    except FileNotFoundError:
        return {"error": "Model file (bed_forecast_model.joblib) not found. Please train the model first."}
    except Exception as e:
        return {"error": f"An error occurred during bed forecast prediction: {e}"}

# ===============================================
# === STAFF ALLOCATION (Unaltered - Hosp) ===
# ===============================================

def train_staff_allocation_model(csv_path='staff_allocation_data.csv', model_output_path='staff_allocation_model.joblib'):
    print(f"Starting staff allocation model training with data from {csv_path}...")
    try:
        df = pd.read_csv(csv_path)
        
        target = 'allocation_decision'
        categorical_features = ['patient_load', 'department', 'shift']
        
        required_cols = categorical_features + [target]
        if not all(col in df.columns for col in required_cols):
            print(f"Error: CSV must contain all of these columns: {required_cols}")
            return
            
        df = df.dropna(subset=required_cols)
        if df.empty:
            print("Error: No data to train on after cleaning.")
            return

        X = df.drop(target, axis=1)
        y = df[target]
        
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
            ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ])
        
        preprocessor = ColumnTransformer(
            transformers=[
                ('cat', categorical_transformer, categorical_features)
            ])
        
        clf = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', DecisionTreeClassifier(random_state=42, class_weight='balanced'))
        ])
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        print("Fitting staff allocation pipeline...")
        clf.fit(X_train, y_train)
        
        y_pred = clf.predict(X_test)
        print("\n--- Model: DecisionTreeClassifier (Staff Allocation) ---")
        print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
        print("Classification Report:\n", classification_report(y_test, y_pred))
        print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
        print("-" * 50 + "\n")
        
        joblib.dump(clf, model_output_path)
        print(f"Staff allocation model successfully saved to {model_output_path}")

    except FileNotFoundError:
        print(f"Error: The file {csv_path} was not found. Please create it first.")
    except Exception as e:
        print(f"An error occurred during staff allocation model training: {e}")

def predict_staff_allocation(input_data_dict, model_path='staff_allocation_model.joblib'):
    try:
        model = joblib.load(model_path)
        
        input_df = pd.DataFrame([input_data_dict])
        
        prediction = model.predict(input_df)[0]
        
        return {
            "allocation_decision": str(prediction)
        }
        
    except FileNotFoundError:
        return {"error": "Model file (staff_allocation_model.joblib) not found. Please train the model first."}
    except Exception as e:
        return {"error": f"An error occurred during staff allocation prediction: {e}"}

# ===============================================
# === HOSPITAL PERFORMANCE (Unaltered - Hosp) ===
# ===============================================

def train_hospital_performance_model(csv_path='hospital_performance_data.csv', model_output_path='hospital_performance_model.joblib'):
    print(f"Starting hospital performance model training with data from {csv_path}...")
    try:
        df = pd.read_csv(csv_path)
        
        features = ['avg_response_time', 'treatment_success_rate', 'patient_satisfaction', 'resource_utilization']
        
        required_cols = features + ['hospital_id']
        if not all(col in df.columns for col in required_cols):
            print(f"Error: CSV must contain all of these columns: {required_cols}")
            return
            
        df_features = df.dropna(subset=features)
        if df_features.empty:
            print("Error: No data to train on after cleaning.")
            return

        X = df_features[features]
        
        pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
            ('kmeans', KMeans(n_clusters=3, random_state=42, n_init=10))
        ])
        
        print("Fitting K-Means hospital performance pipeline...")
        pipeline.fit(X)
        
        print("\n--- Model: K-Means (Hospital Performance) ---")
        inertia = pipeline.named_steps['kmeans'].inertia_
        centers = pipeline.named_steps['kmeans'].cluster_centers_
        print(f"Inertia (Sum of squared distances): {inertia:.4f}")
        print(f"Cluster Centers (Scaled):\n{centers}")
        print("Note: Review centers to map clusters. e.g., low response_time + high success_rate = 'High-performing'")
        print("-" * 50 + "\n")
        
        joblib.dump(pipeline, model_output_path)
        print(f"Hospital performance model successfully saved to {model_output_path}")

    except FileNotFoundError:
        print(f"Error: The file {csv_path} was not found. Please create it first.")
    except Exception as e:
        print(f"An error occurred during hospital performance model training: {e}")

def predict_hospital_performance(input_data_dict, model_path='hospital_performance_model.joblib'):
    try:
        model = joblib.load(model_path)
        
        cluster_map = {0: "Needs Improvement", 1: "High-performing", 2: "Average"}
        
        input_df = pd.DataFrame([input_data_dict])
        features = ['avg_response_time', 'treatment_success_rate', 'patient_satisfaction', 'resource_utilization']
        input_df = input_df[features]
        
        prediction = model.predict(input_df)[0]
        cluster_label = cluster_map.get(int(prediction), "Unknown Segment")
        
        return {
            "performance_cluster": cluster_label,
            "cluster_id": int(prediction)
        }
        
    except FileNotFoundError:
        return {"error": "Model file (hospital_performance_model.joblib) not found. Please train the model first."}
    except Exception as e:
        return {"error": f"An error occurred during performance prediction: {e}"}

# ===============================================
# === PATIENT OUTCOME PREDICTION (Unaltered - Hosp) ===
# ===============================================

def train_recovery_model(csv_path='patient_outcome_data.csv', model_output_path='recovery_model.joblib'):
    print(f"Starting recovery probability model training with data from {csv_path}...")
    try:
        df = pd.read_csv(csv_path)
        
        target = 'recovered'
        numerical_features = ['age', 'bmi', 'heart_rate', 'blood_pressure']
        categorical_features = ['diagnosis', 'treatment_type']
        
        required_cols = numerical_features + categorical_features + [target]
        if not all(col in df.columns for col in required_cols):
            print(f"Error: CSV must contain all of these columns: {required_cols}")
            return
            
        df = df.dropna(subset=required_cols)
        if df.empty:
            print("Error: No data to train on after cleaning.")
            return

        X = df.drop(target, axis=1)
        y = df[target]
        
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
            ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ])
        
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numerical_features),
                ('cat', categorical_transformer, categorical_features)
            ])
        
        clf = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', LogisticRegression(random_state=42, class_weight='balanced'))
        ])
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        print("Fitting recovery probability pipeline...")
        clf.fit(X_train, y_train)
        
        y_pred = clf.predict(X_test)
        print("\n--- Model: Logistic Regression (Recovery Probability) ---")
        print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
        print("Classification Report:\n", classification_report(y_test, y_pred))
        print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
        print("-" * 50 + "\n")
        
        joblib.dump(clf, model_output_path)
        print(f"Recovery probability model successfully saved to {model_output_path}")

    except FileNotFoundError:
        print(f"Error: The file {csv_path} was not found. Please create it first.")
    except Exception as e:
        print(f"An error occurred during recovery model training: {e}")

def predict_recovery(input_data_dict, model_path='recovery_model.joblib'):
    try:
        model = joblib.load(model_path)
        
        input_df = pd.DataFrame([input_data_dict])
        
        prediction = model.predict_proba(input_df)[0][1]
        
        return {
            "recovery_probability": round(prediction, 4)
        }
        
    except FileNotFoundError:
        return {"error": "Model file (recovery_model.joblib) not found. Please train the model first."}
    except Exception as e:
        return {"error": f"An error occurred during recovery prediction: {e}"}

def train_stay_duration_model(csv_path='patient_outcome_data.csv', model_output_path='stay_duration_model.joblib'):
    print(f"Starting stay duration model training with data from {csv_path}...")
    try:
        df = pd.read_csv(csv_path)
        
        target = 'stay_duration_days'
        numerical_features = ['age', 'bmi', 'heart_rate', 'blood_pressure']
        categorical_features = ['diagnosis', 'treatment_type']
        
        required_cols = numerical_features + categorical_features + [target]
        if not all(col in df.columns for col in required_cols):
            print(f"Error: CSV must contain all of these columns: {required_cols}")
            return
            
        df = df.dropna(subset=required_cols)
        if df.empty:
            print("Error: No data to train on after cleaning.")
            return

        X = df.drop(target, axis=1)
        y = df[target]
        
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
            ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ])
        
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numerical_features),
                ('cat', categorical_transformer, categorical_features)
            ])
        
        reg = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('regressor', RandomForestRegressor(random_state=42, n_estimators=100))
        ])
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        print("Fitting stay duration pipeline...")
        reg.fit(X_train, y_train)
        
        y_pred = reg.predict(X_test)
        print("\n--- Model: RandomForestRegressor (Stay Duration) ---")
        print(f"R-squared (R2): {r2_score(y_test, y_pred):.4f}")
        print(f"Mean Absolute Error (MAE): {mean_absolute_error(y_test, y_pred):.4f}")
        print(f"Root Mean Squared Error (RMSE): {np.sqrt(mean_squared_error(y_test, y_pred)):.4f}")
        print("-" * 50 + "\n")
        
        joblib.dump(reg, model_output_path)
        print(f"Stay duration model successfully saved to {model_output_path}")

    except FileNotFoundError:
        print(f"Error: The file {csv_path} was not found. Please create it first.")
    except Exception as e:
        print(f"An error occurred during stay duration model training: {e}")

def predict_stay_duration(input_data_dict, model_path='stay_duration_model.joblib'):
    try:
        model = joblib.load(model_path)
        
        input_df = pd.DataFrame([input_data_dict])
        
        prediction = model.predict(input_df)[0]
        
        predicted_days = max(1, round(prediction))
        
        return {
            "predicted_stay_days": int(predicted_days)
        }
        
    except FileNotFoundError:
        return {"error": "Model file (stay_duration_model.joblib) not found. Please train the model first."}
    except Exception as e:
        return {"error": f"An error occurred during stay duration prediction: {e}"}

# ===============================================
# === NEW: HOSPITAL DISEASE FORECAST (PROPHET) ===
# ===============================================

def train_hospital_disease_forecast_model(csv_path='hospital_disease_data.csv', model_output_path='hospital_disease_models.joblib'):
    """
    Trains multiple Prophet models, one for each disease/HOSPITAL pair.
    
    Assumes 'hospital_disease_data.csv' with columns:
    'date', 'disease_name', 'hospital_id', 'cases'
    """
    print(f"Starting hospital disease forecast model training with data from {csv_path}...")
    try:
        df = pd.read_csv(csv_path)
        
        required_cols = ['date', 'disease_name', 'hospital_id', 'cases']
        if not all(col in df.columns for col in required_cols):
            print(f"Error: CSV must contain all of these columns: {required_cols}")
            return
            
        df['date'] = pd.to_datetime(df['date'])
        df = df.rename(columns={'date': 'ds', 'cases': 'y'})
        
        models = {}
        
        # Group by both hospital_id and disease_name
        for (hospital_id, disease), group_df in df.groupby(['hospital_id', 'disease_name']):
            if len(group_df) < 2: 
                print(f"Skipping {disease} for hospital {hospital_id}: not enough data points.")
                continue
                
            print(f"Training model for: {disease} at hospital {hospital_id}...")
            
            m = Prophet(yearly_seasonality=False, weekly_seasonality=True, daily_seasonality=False)
            m.fit(group_df[['ds', 'y']])
            
            models[(hospital_id, disease)] = m
            
        if not models:
            print("No models were trained. Check your data.")
            return

        print("\n--- Model: Prophet (Hospital Disease Forecast) ---")
        print(f"Successfully trained and saved {len(models)} model(s).")
        print("Models trained for combinations:")
        for key in models.keys():
            print(f"- Hospital {key[0]} / Disease {key[1]}")
        print("-" * 50 + "\n")

        joblib.dump(models, model_output_path)
        print(f"Hospital disease forecast models successfully saved to {model_output_path}")

    except FileNotFoundError:
        print(f"Error: The file {csv_path} was not found. Please create it first.")
    except Exception as e:
        print(f"An error occurred during hospital disease forecast training: {e}")

def predict_hospital_disease_forecast(input_data_dict, model_path='hospital_disease_models.joblib'):
    """
    Predicts the future cases for a specific disease and hospital.
    Input: {'hospital_id': 1, 'disease_name': 'Influenza', 'days_to_predict': 7}
    """
    try:
        models = joblib.load(model_path)
        
        disease = input_data_dict.get('disease_name')
        hospital_id = int(input_data_dict.get('hospital_id'))
        days = int(input_data_dict.get('days_to_predict', 7))
        
        key = (hospital_id, disease)
        
        if key not in models:
            return {"error": f"No forecast model found for {disease} at hospital {hospital_id}. Please train the model."}
            
        m = models[key]
        future = m.make_future_dataframe(periods=days)
        forecast = m.predict(future)
        
        results = []
        forecast_data = forecast.tail(days)
        
        for index, row in forecast_data.iterrows():
            results.append({
                "date": row['ds'].strftime('%Y-%m-%d'),
                "predicted_cases": round(max(0, row['yhat'])),
            })
            
        return {
            "hospital_id": hospital_id,
            "disease_name": disease,
            "forecast": results
        }
        
    except FileNotFoundError:
        return {"error": "Model file (hospital_disease_models.joblib) not found. Please train the model first."}
    except Exception as e:
        return {"error": f"An error occurred during hospital disease forecast prediction: {e}"}


# ===============================================
# === MAIN EXECUTION BLOCK (Updated) ===
# ===============================================

if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "help"
    
    if command == "train":
        csv_file = sys.argv[2] if len(sys.argv) > 2 else '911_calls.csv'
        train_and_save_model(csv_path=csv_file)
        
    elif command == "predict":
        if len(sys.argv) < 3:
            print(json.dumps({"error": "No text provided for prediction."}))
            sys.exit(1)
        input_text = sys.argv[2]
        result = predict_emergency(input_text)
        print(json.dumps(result))
    
    elif command == "train_compat":
        csv_file = sys.argv[2] if len(sys.argv) > 2 else 'compatibility_data.csv'
        train_compatibility_model(csv_path=csv_file)
        
    elif command == "predict_compat":
        if len(sys.argv) < 3:
            print(json.dumps({"error": "No input JSON provided for compatibility check."}))
            sys.exit(1)
        try:
            input_json_string = sys.argv[2]
            input_data = json.loads(input_json_string)
            result = predict_compatibility(input_data)
            print(json.dumps(result))
        except Exception as e:
            print(json.dumps({"error": f"Failed to parse input JSON or predict: {e}"}))
            sys.exit(1)
            
    elif command == "train_recommend":
        csv_file = sys.argv[2] if len(sys.argv) > 2 else 'hospital_data.csv'
        train_recommendation_model(csv_path=csv_file)

    elif command == "predict_recommend":
        if len(sys.argv) < 3:
            print(json.dumps({"error": "No input JSON list provided for recommendation."}))
            sys.exit(1)
        try:
            input_json_string = sys.argv[2]
            result = predict_hospital_recommendation(input_json_string)
            print(json.dumps(result))
        except Exception as e:
            print(json.dumps({"error": f"Failed to parse input JSON or predict: {e}"}))
            sys.exit(1)
            
    elif command == "train_risk":
        csv_file = sys.argv[2] if len(sys.argv) > 2 else 'health_risk_data.csv'
        train_health_risk_model(csv_path=csv_file)

    elif command == "predict_risk":
        if len(sys.argv) < 3:
            print(json.dumps({"error": "No input JSON provided for health risk check."}))
            sys.exit(1)
        try:
            input_json_string = sys.argv[2]
            input_data = json.loads(input_json_string)
            result = predict_health_risk(input_data)
            print(json.dumps(result))
        except Exception as e:
            print(json.dumps({"error": f"Failed to parse input JSON or predict: {e}"}))
            sys.exit(1)
    
    elif command == "train_cluster":
        csv_file = sys.argv[2] if len(sys.argv) > 2 else 'user_activity_data.csv'
        train_activity_cluster_model(csv_path=csv_file)

    elif command == "predict_cluster":
        if len(sys.argv) < 3:
            print(json.dumps({"error": "No input JSON provided for cluster prediction."}))
            sys.exit(1)
        try:
            input_json_string = sys.argv[2]
            input_data = json.loads(input_json_string)
            result = predict_activity_cluster(input_data)
            print(json.dumps(result))
        except Exception as e:
            print(json.dumps({"error": f"Failed to parse input JSON or predict: {e}"}))
            sys.exit(1)
            
    elif command == "train_forecast":
        csv_file = sys.argv[2] if len(sys.argv) > 2 else 'user_forecast_data.csv'
        train_behavior_forecast_model(csv_path=csv_file)

    elif command == "predict_forecast":
        if len(sys.argv) < 3:
            print(json.dumps({"error": "No input JSON provided for forecast prediction."}))
            sys.exit(1)
        try:
            input_json_string = sys.argv[2]
            input_data = json.loads(input_json_string)
            result = predict_behavior_forecast(input_data)
            print(json.dumps(result))
        except Exception as e:
            print(json.dumps({"error": f"Failed to parse input JSON or predict: {e}"}))
            sys.exit(1)
            
    elif command == "train_hotspot":
        csv_file = sys.argv[2] if len(sys.argv) > 2 else 'emergency_hotspot_data.csv'
        train_emergency_hotspot_model(csv_path=csv_file)

    elif command == "predict_hotspot":
        if len(sys.argv) < 3:
            print(json.dumps({"error": "No input JSON list provided for hotspot prediction."}))
            sys.exit(1)
        try:
            input_json_string = sys.argv[2]
            result = predict_emergency_hotspots(input_json_string)
            print(json.dumps(result))
        except Exception as e:
            print(json.dumps({"error": f"Failed to parse input JSON or predict: {e}"}))
            sys.exit(1)

    elif command == "train_forecast_outbreak":
        csv_file = sys.argv[2] if len(sys.argv) > 2 else 'outbreak_data.csv'
        train_outbreak_forecast_model(csv_path=csv_file)

    elif command == "predict_forecast_outbreak":
        if len(sys.argv) < 3:
            print(json.dumps({"error": "No input JSON provided for outbreak forecast."}))
            sys.exit(1)
        try:
            input_json_string = sys.argv[2]
            input_data = json.loads(input_json_string)
            result = predict_outbreak_forecast(input_data)
            print(json.dumps(result))
        except Exception as e:
            print(json.dumps({"error": f"Failed to parse input JSON or predict: {e}"}))
            sys.exit(1)

    elif command == "train_severity":
        csv_file = sys.argv[2] if len(sys.argv) > 2 else 'emergency_severity_data.csv'
        train_severity_model(csv_path=csv_file)

    elif command == "predict_severity":
        if len(sys.argv) < 3:
            print(json.dumps({"error": "No input JSON provided for severity prediction."}))
            sys.exit(1)
        try:
            input_json_string = sys.argv[2]
            input_data = json.loads(input_json_string)
            result = predict_severity(input_data)
            print(json.dumps(result))
        except Exception as e:
            print(json.dumps({"error": f"Failed to parse input JSON or predict: {e}"}))
            sys.exit(1)
            
    elif command == "train_availability":
        csv_file = sys.argv[2] if len(sys.argv) > 2 else 'donor_availability_data.csv'
        train_availability_model(csv_path=csv_file)

    elif command == "predict_availability":
        if len(sys.argv) < 3:
            print(json.dumps({"error": "No input JSON provided for availability prediction."}))
            sys.exit(1)
        try:
            input_json_string = sys.argv[2]
            input_data = json.loads(input_json_string)
            result = predict_availability(input_data)
            print(json.dumps(result))
        except Exception as e:
            print(json.dumps({"error": f"Failed to parse input JSON or predict: {e}"}))
            sys.exit(1)

    elif command == "train_allocation":
        model_path = sys.argv[2] if len(sys.argv) > 2 else 'allocation_q_table.joblib'
        train_allocation_model(model_output_path=model_path)

    elif command == "predict_allocation":
        if len(sys.argv) < 3:
            print(json.dumps({"error": "No input JSON provided for allocation prediction."}))
            sys.exit(1)
        try:
            input_json_string = sys.argv[2]
            input_data = json.loads(input_json_string)
            result = predict_allocation(input_data)
            print(json.dumps(result))
        except Exception as e:
            print(json.dumps({"error": f"Failed to parse input JSON or predict: {e}"}))
            sys.exit(1)

    elif command == "train_policy_seg":
        csv_file = sys.argv[2] if len(sys.argv) > 2 else 'policy_data.csv'
        train_policy_segmentation_model(csv_path=csv_file)

    elif command == "predict_policy_seg":
        if len(sys.argv) < 3:
            print(json.dumps({"error": "No input JSON provided for policy segmentation."}))
            sys.exit(1)
        try:
            input_json_string = sys.argv[2]
            input_data = json.loads(input_json_string)
            result = predict_policy_segmentation(input_data)
            print(json.dumps(result))
        except Exception as e:
            print(json.dumps({"error": f"Failed to parse input JSON or predict: {e}"}))
            sys.exit(1)
            
    elif command == "train_perf_score":
        csv_file = sys.argv[2] if len(sys.argv) > 2 else 'policy_data.csv'
        train_healthcare_performance_model(csv_path=csv_file)

    elif command == "predict_perf_score":
        if len(sys.argv) < 3:
            print(json.dumps({"error": "No input JSON provided for performance score prediction."}))
            sys.exit(1)
        try:
            input_json_string = sys.argv[2]
            input_data = json.loads(input_json_string)
            result = predict_healthcare_performance(input_data)
            print(json.dumps(result))
        except Exception as e:
            print(json.dumps({"error": f"Failed to parse input JSON or predict: {e}"}))
            sys.exit(1)
            
    elif command == "train_anomaly":
        csv_file = sys.argv[2] if len(sys.argv) > 2 else 'anomaly_data.csv'
        train_anomaly_detection_model(csv_path=csv_file)

    elif command == "predict_anomaly":
        if len(sys.argv) < 3:
            print(json.dumps({"error": "No input JSON provided for anomaly detection."}))
            sys.exit(1)
        try:
            input_json_string = sys.argv[2]
            input_data = json.loads(input_json_string)
            result = predict_anomaly(input_data)
            print(json.dumps(result))
        except Exception as e:
            print(json.dumps({"error": f"Failed to parse input JSON or predict: {e}"}))
            sys.exit(1)
            
    elif command == "train_hosp_severity":
        csv_file = sys.argv[2] if len(sys.argv) > 2 else 'hospital_severity_data.csv'
        train_hospital_severity_model(csv_path=csv_file)

    elif command == "predict_hosp_severity":
        if len(sys.argv) < 3:
            print(json.dumps({"error": "No input JSON provided for hospital severity prediction."}))
            sys.exit(1)
        try:
            input_json_string = sys.argv[2]
            input_data = json.loads(input_json_string)
            result = predict_hospital_severity(input_data)
            print(json.dumps(result))
        except Exception as e:
            print(json.dumps({"error": f"Failed to parse input JSON or predict: {e}"}))
            sys.exit(1)
            
    elif command == "train_eta":
        csv_file = sys.argv[2] if len(sys.argv) > 2 else 'eta_data.csv'
        train_eta_model(csv_path=csv_file)

    elif command == "predict_eta":
        if len(sys.argv) < 3:
            print(json.dumps({"error": "No input JSON provided for ETA prediction."}))
            sys.exit(1)
        try:
            input_json_string = sys.argv[2]
            input_data = json.loads(input_json_string)
            result = predict_eta_route(input_data)
            print(json.dumps(result))
        except Exception as e:
            print(json.dumps({"error": f"Failed to parse input JSON or predict: {e}"}))
            sys.exit(1)
            
    elif command == "train_bed_forecast":
        csv_file = sys.argv[2] if len(sys.argv) > 2 else 'hospital_resource_data.csv'
        train_bed_forecast_model(csv_path=csv_file)

    elif command == "predict_bed_forecast":
        if len(sys.argv) < 3:
            print(json.dumps({"error": "No input JSON provided for bed forecast prediction."}))
            sys.exit(1)
        try:
            input_json_string = sys.argv[2]
            input_data = json.loads(input_json_string)
            result = predict_bed_forecast(input_data)
            print(json.dumps(result))
        except Exception as e:
            print(json.dumps({"error": f"Failed to parse input JSON or predict: {e}"}))
            sys.exit(1)
            
    elif command == "train_staff_alloc":
        csv_file = sys.argv[2] if len(sys.argv) > 2 else 'staff_allocation_data.csv'
        train_staff_allocation_model(csv_path=csv_file)

    elif command == "predict_staff_alloc":
        if len(sys.argv) < 3:
            print(json.dumps({"error": "No input JSON provided for staff allocation prediction."}))
            sys.exit(1)
        try:
            input_json_string = sys.argv[2]
            input_data = json.loads(input_json_string)
            result = predict_staff_allocation(input_data)
            print(json.dumps(result))
        except Exception as e:
            print(json.dumps({"error": f"Failed to parse input JSON or predict: {e}"}))
            sys.exit(1)
            
    elif command == "train_hosp_perf":
        csv_file = sys.argv[2] if len(sys.argv) > 2 else 'hospital_performance_data.csv'
        train_hospital_performance_model(csv_path=csv_file)

    elif command == "predict_hosp_perf":
        if len(sys.argv) < 3:
            print(json.dumps({"error": "No input JSON provided for hospital performance prediction."}))
            sys.exit(1)
        try:
            input_json_string = sys.argv[2]
            input_data = json.loads(input_json_string)
            result = predict_hospital_performance(input_data)
            print(json.dumps(result))
        except Exception as e:
            print(json.dumps({"error": f"Failed to parse input JSON or predict: {e}"}))
            sys.exit(1)
            
    elif command == "train_recovery":
        csv_file = sys.argv[2] if len(sys.argv) > 2 else 'patient_outcome_data.csv'
        train_recovery_model(csv_path=csv_file)

    elif command == "predict_recovery":
        if len(sys.argv) < 3:
            print(json.dumps({"error": "No input JSON provided for recovery prediction."}))
            sys.exit(1)
        try:
            input_json_string = sys.argv[2]
            input_data = json.loads(input_json_string)
            result = predict_recovery(input_data)
            print(json.dumps(result))
        except Exception as e:
            print(json.dumps({"error": f"Failed to parse input JSON or predict: {e}"}))
            sys.exit(1)
            
    elif command == "train_stay":
        csv_file = sys.argv[2] if len(sys.argv) > 2 else 'patient_outcome_data.csv'
        train_stay_duration_model(csv_path=csv_file)

    elif command == "predict_stay":
        if len(sys.argv) < 3:
            print(json.dumps({"error": "No input JSON provided for stay duration prediction."}))
            sys.exit(1)
        try:
            input_json_string = sys.argv[2]
            input_data = json.loads(input_json_string)
            result = predict_stay_duration(input_data)
            print(json.dumps(result))
        except Exception as e:
            print(json.dumps({"error": f"Failed to parse input JSON or predict: {e}"}))
            sys.exit(1)

    # --- NEW: Commands for Hospital Disease Forecast Model ---
    elif command == "train_hosp_disease":
        csv_file = sys.argv[2] if len(sys.argv) > 2 else 'hospital_disease_data.csv'
        train_hospital_disease_forecast_model(csv_path=csv_file)

    elif command == "predict_hosp_disease":
        if len(sys.argv) < 3:
            print(json.dumps({"error": "No input JSON provided for hospital disease forecast."}))
            sys.exit(1)
        try:
            input_json_string = sys.argv[2]
            input_data = json.loads(input_json_string)
            result = predict_hospital_disease_forecast(input_data)
            print(json.dumps(result))
        except Exception as e:
            print(json.dumps({"error": f"Failed to parse input JSON or predict: {e}"}))
            sys.exit(1)
            
    else:
        print(json.dumps({"error": "Invalid command. Use 'train', 'predict', ... 'predict_hosp_perf', 'train_recovery', 'predict_recovery', 'train_stay', 'predict_stay', 'train_hosp_disease', or 'predict_hosp_disease'."}))
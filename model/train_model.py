import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV # ADDED GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import mlflow
import mlflow.xgboost
from pathlib import Path
from model.utils import save_pickle
import argparse

def load_data(fp="data/career_data.csv"):
    return pd.read_csv(fp)

def prepare(Xy):
    X = Xy.drop("preferred_domain", axis=1)
    y_raw = Xy["preferred_domain"]
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    return X, y, le

# We don't need the 'train' function anymore, 
# GridSearchCV will handle the training.

def main(args):
    Path("model_artifacts").mkdir(exist_ok=True)
    
    # --- FIX 1: GENERATE MORE DATA ---
    # 200 rows is too small. Let's use 10000.
    if not Path("data/career_data.csv").exists():
        from model.generate_data import generate_csv
        print("Generating 10000 data rows...")
        generate_csv(rows=10000) # CHANGED: Generate more data
    else:
        # Optional: Force regeneration if data is old
        from model.generate_data import generate_csv
        print("Re-generating 10000 data rows for better training...")
        generate_csv(rows=10000) # CHANGED: Generate more data

    df = load_data()
    X, y, le = prepare(df)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=args.test_size, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    mlflow.set_experiment("career_recommender")

    with mlflow.start_run():
        
        # --- FIX 2: HYPERPARAMETER TUNING ---
        print("Starting Hyperparameter Tuning with GridSearchCV...")
        
        # 1. Define the model
        model_base = XGBClassifier(
            random_state=42,
            use_label_encoder=False,
            eval_metric='mlogloss'
        )

        # 2. Define the settings (parameters) to test
        param_grid = {
            'n_estimators': [100, 200, 300],
            'learning_rate': [0.01, 0.1, 0.3],
            'max_depth': [3, 5, 7]
        }

        # 3. Set up the Grid Search
        # cv=3 means 3-fold cross-validation. n_jobs=-1 uses all your computer's cores.
        grid_search = GridSearchCV(
            estimator=model_base, 
            param_grid=param_grid, 
            cv=3, 
            n_jobs=-1, 
            scoring='accuracy',
            verbose=2
        )

        # 4. Run the tuning! This will take a few minutes.
        grid_search.fit(X_train_scaled, y_train)

        # 5. Get the BEST model and its parameters
        model = grid_search.best_estimator_
        best_params = grid_search.best_params_
        
        print(f"Tuning finished. Best params found: {best_params}")
        # --- END OF FIX 2 ---
        
        preds = model.predict(X_test_scaled)
        acc = accuracy_score(y_test, preds)

        # log to mlflow
        mlflow.log_param("test_size", args.test_size)
        # Log the BEST parameters found
        mlflow.log_params(best_params) 
        
        mlflow.log_metric("accuracy", float(acc))
        mlflow.xgboost.log_model(model, "career_model")

        # save artifacts
        save_pickle(model, "model_artifacts/career_model.pkl")
        save_pickle(scaler, "model_artifacts/scaler.pkl")
        save_pickle(le, "model_artifacts/label_encoder.pkl")

        # save evaluation files
        cr = classification_report(y_test, preds, output_dict=True, target_names=le.classes_)
        cm = confusion_matrix(y_test, preds)
        import json, numpy as np
        with open("model_artifacts/classification_report.json", "w") as f:
            json.dump(cr, f, indent=2)
        np.savetxt("model_artifacts/confusion_matrix.csv", cm, delimiter=",", fmt="%d")

    print("Training finished. Accuracy:", acc)
    print("Artifacts saved to model_artifacts/")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_size", type=float, default=0.2)
    # We don't need the other args, GridSearchCV will find them.
    args = parser.parse_args()
    main(args)
import pickle
import mlflow
import os

def save_artifacts(model, scaler, model_name):
    """
    Guarda el modelo y el escalador como artefactos en el run actual de MLflow.
    """
    # Guardar archivos temporalmente
    paths = {
        "model": f"{model_name}.pkl",
        "scaler": "scaler.pkl"
    }
    
    with open(paths["model"], "wb") as f:
        pickle.dump(model, f)
    with open(paths["scaler"], "wb") as f:
        pickle.dump(scaler, f)
    
    # Subir a MLflow
    mlflow.log_artifact(paths["model"])
    mlflow.log_artifact(paths["scaler"])
    
    # Limpieza local
    for p in paths.values():
        if os.path.exists(p):
            os.remove(p)
import mlflow
from src.data_prep import load_and_prep
from src.train_aft import train_lognormal

if __name__ == "__main__":
    mlflow.set_experiment("Analisis_Bombas_Industriales")
    
    print("Cargando datos...")
    train, test, _ = load_and_prep('data/raw/base_bombas_industriales.xlsx')
    
    print("Entrenando Log-Normal...")
    model = train_lognormal(train, test)
    
    print("Proceso completado. Revisa 'mlflow ui' para ver los resultados.")
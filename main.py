import mlflow
from src.data_prep import load_and_prep
from src.train_aft import train_all_aft
from src.train_penalized import train_all_cox
import warnings
import logging

# Silenciar RuntimeWarnings de optimización (como los de autograd)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# Opcional: Silenciar mensajes informativos de MLflow si quieres más limpieza
logging.getLogger("mlflow").setLevel(logging.ERROR)

if __name__ == "__main__":
    # Configuración del experimento en MLflow
    # Esto agrupará todos los runs bajo el mismo nombre para compararlos fácilmente
    mlflow.set_experiment("Analisis_Bombas_Industriales")
    
    # 1. Carga y preparación (Crea el set de train/test y el scaler único)
    print("--- 1/3: Cargando y escalando datos de bombas industriales ---")
    df_train, df_test, scaler = load_and_prep('data/raw/base_bombas_industriales.xlsx')
    
    # 2. Familia AFT (Ejercicio 2 de la tarea)
    # Entrenará Log-Normal, Weibull y Log-Logistic registrando sus AIC y C-index
    print("--- 2/3: Entrenando modelos AFT (LogNormal, Weibull, LogLogistic) ---")
    train_all_aft(df_train, df_test, scaler)
    
    # 3. Familia Cox y Penalizados (Ejercicios 3 y 4 de la tarea)
    # Entrenará Cox Base, Reducido, Lasso y Elastic Net con sus Partial AIC
    print("--- 3/3: Entrenando modelos de Cox y regularización (Lasso/E-Net) ---")
    train_all_cox(df_train, df_test, scaler)
    
    print("Proceso completado con éxito.")
    print("Ejecuta 'mlflow ui --port 5050' para comparar los resultados de la tarea.")
import mlflow
import pickle
import os
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from src.utils import save_artifacts

def train_all_cox(df_train, df_test, scaler):
    # Modelo Reducido (3 variables) vs Base (4 variables)
    configs = {
        "Cox_Reducido": ['sello_reforzado', 'temperatura_aceite_c', 'sobrecarga_frecuente'],
        "Cox_Base": ['sello_reforzado', 'mantencion_programada', 'temperatura_aceite_c', 'sobrecarga_frecuente']
    }

    for name, vars_choice in configs.items():
        with mlflow.start_run(run_name=name):
            cph = CoxPHFitter()
            cph.fit(df_train[['tiempo_horas', 'falla'] + vars_choice], 
                    duration_col='tiempo_horas', event_col='falla')
            
            c_index = concordance_index(df_test['tiempo_horas'], 
                                       -cph.predict_partial_hazard(df_test[vars_choice]), 
                                       df_test['falla'])
            
            mlflow.log_metric("c_index", c_index)
            mlflow.log_metric("partial_aic", cph.AIC_partial_)
            save_artifacts(cph, scaler, f"{name}.pkl")

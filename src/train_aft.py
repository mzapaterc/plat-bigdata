import mlflow
from lifelines import LogNormalAFTFitter, WeibullAFTFitter, LogLogisticAFTFitter
from lifelines.utils import concordance_index
from src.utils import save_artifacts

def train_all_aft(df_train, df_test, scaler):
    var_modelo = ['tiempo_horas', 'falla', 'sello_reforzado', 'mantencion_programada',
                  'temperatura_aceite_c', 'sobrecarga_frecuente']
    
    distribuciones = {
        "AFT_LogNormal": LogNormalAFTFitter(),
        "AFT_Weibull": WeibullAFTFitter(),
        "AFT_LogLogistic": LogLogisticAFTFitter()
    }

    for name, model in distribuciones.items():
        with mlflow.start_run(run_name=name):
            model.fit(df_train[var_modelo], duration_col='tiempo_horas', event_col='falla')
            
            # C-index en test
            c_index = concordance_index(df_test['tiempo_horas'], 
                                       model.predict_median(df_test[var_modelo]), 
                                       df_test['falla'])
            
            mlflow.log_metric("c_index", c_index)
            mlflow.log_metric("aic", model.AIC_)
            mlflow.log_param("distribucion", name.split('_')[1])
            
            # Helper para guardar (el que creamos antes)
            save_artifacts(model, scaler, f"{name}.pkl")
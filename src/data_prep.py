import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_and_prep(path):# En src/data_prep.py
    df = pd.read_excel(path, engine='openpyxl')
    # Definimos columnas según tu notebook
    var_num = ['temperatura_aceite_c', 'vibracion_mm', 'caudal_m3h', 
               'antiguedad_anos', 'humedad_ambiente', 'arranques_diarios']
    
    df_train, df_test = train_test_split(df, test_size=0.2, random_state=1779, stratify=df['falla'])
    
    scaler = StandardScaler()
    df_train[var_num] = scaler.fit_transform(df_train[var_num])
    df_test[var_num] = scaler.transform(df_test[var_num])
    
    return df_train, df_test, scaler
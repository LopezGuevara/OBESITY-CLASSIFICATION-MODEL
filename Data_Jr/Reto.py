import pandas as pd
import pyodbc
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix,accuracy_score,recall_score,precision_score,f1_score,classification_report

# --- Conexión ---
CONNECTION_STRING = (
    'DRIVER={ODBC Driver 17 for SQL Server};'
    'SERVER=localhost;'
    'DATABASE=Reto_Data;'
    'Trusted_Connection=yes;'
)
TABLE_NAME = 'ObesityData'

try:

    cnxn = pyodbc.connect(CONNECTION_STRING)
    sql_query = f"SELECT * FROM {TABLE_NAME}"
    df = pd.read_sql(sql_query, cnxn)
    cnxn.close()

    print("="*100)
    print("ANÁLISIS EXPLORATORIO DE DATOS".center(100))
    print("="*100)

    print("\n1.Dimensiones del DataFrame:")
    print(f"Filas: {df.shape[0]} | Columnas: {df.shape[1]}")

    print("\n2.Nombres de columnas:")
    print(df.columns.tolist())

    print("\n3.Tipos de datos:")
    print(df.dtypes)

    print("\n4.Valores nulos por columna:")
    print(df.isnull().sum())

    print("\n5.Filas duplicadas:")
    print(df.duplicated().sum())

    print("\n6.Resumen estadístico:")
    print(df.describe())

    print("\n7.Valores únicos por columna categórica:")
    print(df.describe(include='O'))

    print("\n8.Matriz de correlación:")
    num_cols=df.select_dtypes(include='number').columns
    sns.heatmap(df[num_cols].corr(),annot=True)

    print("\n9.Distribucion de datos numéricas:")
    for col in num_cols:
        sns.histplot(df[col],kde=True)
        plt.show()

    print("\n10.Distribucion de datos categóricos:")
    cat_cols=df.select_dtypes(include='O').columns
    for c in cat_cols:
        sns.barplot(df[c])
        plt.show()

    print("\n" + "="*100)
    print("EDA FINALIZADO".center(100))
    print("="*100)


    print("\n" + "="*100)
    print("PREPROCESAMIENTO DE DATOS".center(100))
    print("="*100)

    data = df.copy()

    if 'Id' in data.columns:
        data.drop(columns=['Id'], inplace=True)

    dic={'Female':0,'Male':1}
    data['Gender']=data['Gender'].map(dic)

    dic_y_n={'no':0,'yes':1}
    data['FAVC']=data['FAVC'].map(dic_y_n)
    data['SCC']=data['SCC'].map(dic_y_n)
    data['family_history_with_overweight']=data['family_history_with_overweight'].map(dic_y_n)
    data['SMOKE']=data['SMOKE'].map(dic_y_n)

    dic_calc={'no':.25,'Sometimes':.5,'Frequently':.75,'Always':1}
    data['CALC']=data['CALC'].map(dic_calc)
    data['CAEC']=data['CAEC'].map(dic_calc)

    dic_mtrans={'Public_Transportation':.4,'Walking':.2,'Automobile':1,'Motorbike':.6,'Bike':.8}
    data['MTRANS']=data['MTRANS'].map(dic_mtrans)

    dic_ob={'Insufficient_Weight':0,'Normal_Weight':1,'Overweight_Level_I':2,'Overweight_Level_II':3,'Obesity_Type_I':4,'Obesity_Type_II':5,'Obesity_Type_III':6}
    data['NObeyesdad']=data['NObeyesdad'].map(dic_ob)

    X = data.drop(columns=['NObeyesdad'],axis=1)
    y = data['NObeyesdad']

    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.2,random_state=0,shuffle=True,stratify=y)

    print(f"\nConjunto de entrenamiento: {X_train.shape[0]} filas")
    print(f"\nConjunto de prueba: {X_test.shape[0]} filas")

    scaler=StandardScaler()
    X_train=scaler.fit_transform(X_train)
    X_test=scaler.transform(X_test)

    print("\n" + "="*100)
    print("ENTRENAMIENTO DEL MODELO".center(100))
    print("="*100)

    model = RandomForestClassifier(n_estimators=600, random_state=10, max_depth=300)

    model.fit(X_train, y_train)

    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    print('\nAccuracy en train: ',accuracy_score(y_train,y_pred_train))
    print('\nAccuracy en test: ',accuracy_score(y_test,y_pred_test))

    print("\n--- Reporte de Clasificación ---")
    print(classification_report(y_test, y_pred_test))

    cm = confusion_matrix(y_test, y_pred_test)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title("Matriz de Confusión - Random Forest")
    plt.xlabel("Predicción")
    plt.ylabel("Valor Real")
    plt.show()

    importances = pd.Series(model.feature_importances_, index=X.columns)
    importances.sort_values(ascending=False).head(10).plot(kind='barh', figsize=(8,5))
    plt.title("Importancia de las Variables en la Predicción")
    plt.gca().invert_yaxis()
    plt.show()

except pyodbc.Error as ex:
    print(f"Error de Conexión/Extracción (pyodbc): {ex}")

except Exception as e:
    print(f"Error General: {e}")

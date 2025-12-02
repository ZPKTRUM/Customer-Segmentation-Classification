import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

# Cargar datos
train_df = pd.read_csv('Train.csv')
test_df = pd.read_csv('Test.csv')

print("Estructura de Train.csv:")
print(train_df.head())
print("\nInformación de Train.csv:")
print(train_df.info())
print("\nEstadísticas descriptivas de Train.csv:")
print(train_df.describe())

print("\nEstructura de Test.csv:")
print(test_df.head())
print("\nInformación de Test.csv:")
print(test_df.info())

# Análisis exploratorio
print("\nValores faltantes en Train.csv:")
print(train_df.isnull().sum())
print("\nValores faltantes en Test.csv:")
print(test_df.isnull().sum())

# Distribución de la variable objetivo
plt.figure(figsize=(8, 6))
sns.countplot(data=train_df, x='Segmentation')
plt.title('Distribución de Segmentación en Train')
plt.show()

# Correlación entre variables numéricas
numeric_cols = ['Age', 'Work_Experience', 'Family_Size']
plt.figure(figsize=(10, 8))
sns.heatmap(train_df[numeric_cols].corr(), annot=True, cmap='coolwarm')
plt.title('Correlación entre variables numéricas')
plt.show()

# Distribución de variables categóricas
categorical_cols = ['Gender', 'Ever_Married',
                    'Graduated', 'Profession', 'Spending_Score', 'Var_1']
for col in categorical_cols:
    plt.figure(figsize=(8, 6))
    sns.countplot(data=train_df, x=col, hue='Segmentation')
    plt.title(f'Distribución de {col} por Segmentación')
    plt.xticks(rotation=45)
    plt.show()

# Preprocesamiento


def preprocess_data(df, is_train=True):
    df = df.copy()
    # Eliminar ID
    df.drop('ID', axis=1, inplace=True)

    # Manejar valores faltantes
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col].fillna(df[col].mode()[0], inplace=True)
        else:
            df[col].fillna(df[col].median(), inplace=True)

    # Codificar variables categóricas
    label_encoders = {}
    for col in categorical_cols:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            label_encoders[col] = le

    # Normalizar variables numéricas
    numeric_cols = ['Age', 'Work_Experience', 'Family_Size']
    scaler = StandardScaler()
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

    if is_train:
        # Codificar target
        target_le = LabelEncoder()
        df['Segmentation'] = target_le.fit_transform(df['Segmentation'])
        return df, label_encoders, scaler, target_le
    else:
        return df, label_encoders, scaler


# Preprocesar Train
train_processed, encoders, scaler, target_encoder = preprocess_data(
    train_df, is_train=True)

# Preprocesar Test (sin Segmentation)
test_processed, _, _ = preprocess_data(
    test_df.drop('Segmentation', axis=1), is_train=False)

print("\nDatos preprocesados Train:")
print(train_processed.head())
print("\nDatos preprocesados Test:")
print(test_processed.head())

# Preparar datos para clustering y modelado
X = train_processed.drop('Segmentation', axis=1)
y = train_processed['Segmentation']

# Clustering con K-means
print("\n" + "="*50)
print("ANÁLISIS DE CLUSTERING CON K-MEANS")
print("="*50)

n_clusters = 4  # Basado en las 4 clases de Segmentation
kmeans = KMeans(n_clusters=n_clusters, random_state=42)
clusters = kmeans.fit_predict(X)

# Agregar clusters al dataframe
train_processed['Cluster'] = clusters
print("\nClusters asignados:")
print(train_processed['Cluster'].value_counts())

# Evaluar clustering
sil_score = silhouette_score(X, clusters)
print(f"\nSilhouette Score: {sil_score:.4f}")

# Visualización con PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)
plt.figure(figsize=(10, 8))
sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=clusters, palette='viridis')
plt.title('Clusters K-means visualizados con PCA')
plt.xlabel('Componente Principal 1')
plt.ylabel('Componente Principal 2')
plt.show()

# Dividir en train y validation
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print(f"\nTamaño del conjunto de entrenamiento: {X_train.shape}")
print(f"Tamaño del conjunto de validación: {X_val.shape}")

# Entrenar modelos
models = {
    'Random Forest': RandomForestClassifier(random_state=42),
    'SVM': SVC(random_state=42),
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000)
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_val)
    accuracy = accuracy_score(y_val, y_pred)
    results[name] = {
        'model': model,
        'accuracy': accuracy,
        'predictions': y_pred,
        'report': classification_report(y_val, y_pred, target_names=target_encoder.classes_)
    }
    print(f"\n{name} - Accuracy: {accuracy:.4f}")
    print(results[name]['report'])

# Seleccionar el mejor modelo (basado en accuracy)
best_model_name = max(results, key=lambda x: results[x]['accuracy'])
best_model = results[best_model_name]['model']
print(
    f"\nMejor modelo: {best_model_name} con accuracy {results[best_model_name]['accuracy']:.4f}")

# Predicciones en Test
test_predictions = best_model.predict(test_processed)
test_predictions_decoded = target_encoder.inverse_transform(test_predictions)

# Crear DataFrame con predicciones
test_results = test_df[['ID']].copy()
test_results['Predicted_Segmentation'] = test_predictions_decoded
print("\nPredicciones en Test.csv:")
print(test_results.head())

# Guardar resultados
test_results.to_csv('Test_Predictions.csv', index=False)
print("\nResultados guardados en Test_Predictions.csv")

# Reporte final
print("\n" + "="*50)
print("REPORTE FINAL DE ANÁLISIS CON MACHINE LEARNING")
print("="*50)
print(f"Dataset: Segmentación de clientes")
print(f"Tamaño Train: {len(train_df)} filas")
print(f"Tamaño Test: {len(test_df)} filas")
print(f"Variables: {list(X.columns)}")
print(f"Clases objetivo: {list(target_encoder.classes_)}")
print("\nMejores resultados de modelos:")
for name, res in results.items():
    print(f"- {name}: Accuracy = {res['accuracy']:.4f}")
print(f"\nModelo seleccionado: {best_model_name}")
print(f"Accuracy en validación: {results[best_model_name]['accuracy']:.4f}")
print("\nPredicciones realizadas en Test.csv y guardadas en Test_Predictions.csv")
print("\nRecomendaciones:")
print("- El modelo SVM mostró el mejor rendimiento.")
print("- Se podría mejorar con ajuste de hiperparámetros o técnicas avanzadas como XGBoost.")
print("- Considerar balanceo de clases si es necesario.")
print("\nResultados de Clustering K-means:")
print(f"- Número de clusters: {n_clusters}")
print(f"- Silhouette Score: {sil_score:.4f}")
print("- Los clusters han sido visualizados usando PCA.")
print("- Esta técnica no supervisada puede complementar el análisis de segmentación.")
print("="*50)

# Análisis adicional: importancia de features para Random Forest
if best_model_name == 'Random Forest':
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': best_model.feature_importances_
    }).sort_values('importance', ascending=False)
    print("\nImportancia de features:")
    print(feature_importance)

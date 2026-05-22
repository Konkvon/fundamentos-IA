import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import load_iris
import pandas as pd

dataset = load_iris()
df = pd.DataFrame(data=dataset.data, columns=dataset.feature_names)
df['species'] = dataset.target

scaler = StandardScaler()
X_scaled = scaler.fit_transform(df.drop(columns=['species']))

X = df.iloc[:, :-1]  # Todas as colunas exceto a última
y = df['species']

X_train, X_test, y_train, y_test = train_test_split(X_scaled, df['species'], test_size=0.2, random_state=42)

tree_model = DecisionTreeClassifier()
tree_model.fit(X_train, y_train)
tree_accuracy = accuracy_score(y_test, tree_model.predict(X_test))
print(f"Acurácia do modelo = {tree_accuracy * 100:.2f}%")

cross_val_scores = cross_val_score(tree_model, X, y, cv=5)
print(f'Acurácia média na validação cruzada: {cross_val_scores.mean():.2f}')

nova_amostra = np.array([[5.1, 3.5, 1.4, 0.2]])
predicao = tree_model.predict(nova_amostra)
print(f'Classe prevista para a nova amostra: {dataset.target_names[predicao[0]]}')




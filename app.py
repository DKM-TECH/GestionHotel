import pandas as pd
from sklearn.tree import DecisionTreeClassifier

#chargement du dataset 

diabete=pd.read_csv("diabetes.csv")

#print(diabete)

features=['Glucose','Insulin','Age']
X=diabete[features]
Y=diabete['Outcome']


modele1=DecisionTreeClassifier(random_state=42)
modele1.fit(X,Y)

#PREDICTION EN TEMPS EN REEL du TIC TAC 
Sucre=int(input("MAMAN TO PAPA BETA TAUX YA SUCRE SVP : "))
Insulin=int(input("MAMAN TO PAPA BETA TAUX YA INSULIN SVP : "))
Age=int(input("MAMAN TO PAPA BETA AGE NAYO SVP : "))

#tableau de nouvelles données avec librairies NUMPY
import numpy as np

New_data=np.array([[Sucre,Insulin,Age]])

Result=modele1.predict(New_data)
classesR=['AZA NA DIABETE TE','AZA NA DIABETE']
print("Mutu nayo aza na classe : ",Result,"elingi koloba",classesR[Result[0]])
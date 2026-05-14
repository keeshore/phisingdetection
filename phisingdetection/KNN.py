import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import r2_score
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.feature_selection import RFE
import seaborn as sns
sns.set(style="white")
sns.set(style="whitegrid", color_codes=True)
from mlxtend.feature_selection import SequentialFeatureSelector as SFS
from six import StringIO



def process(path):
	colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#8c564b"]
	explode = (0.1, 0, 0, 0, 0)  
       

	# Load the digits dataset
	df = pd.read_csv(path)
	df.columns = ['having_IP_Address',
	'URL_Length',
	'Shortining_Service',
	'having_At_Symbol',
	'double_slash_redirecting',
	'Prefix_Suffix',
	'having_Sub_Domain',
	'SSLfinal_State',
	'Domain_registeration_length',
	'Favicon',
	'port',
		'HTTPS_token',
	'Request_URL',
	'URL_of_Anchor',
	'Links_in_tags',
	'SFH',
	'Submitting_to_email',
	'Abnormal_URL',
		'Redirect',
	'on_mouseover',
	'RightClick',
	'popUpWidnow',
	'Iframe',
	'age_of_domain',
	'DNSRecord',
	'web_traffic ',
	'Page_Rank',
	'Google_Index',
	'Links_pointing_to_page',
	'Statistical_report',
	'Result']

	X = df[df.columns[:-1]].values
	y = df[['Result']].values
	names = df.head()


	knn = KNeighborsClassifier(n_neighbors=4)
	sfs1 = SFS(knn,k_features=3,forward=True,floating=False,verbose=2,scoring='accuracy',cv=0)
	sfs1 = sfs1.fit(X, y)
	print("-----------------")
	print(sfs1.k_feature_idx_)
	XX=[]
	YY=[]
	for kk in sfs1.k_feature_idx_:
		print(kk)
		print(df.columns[kk])
		XX.append(df.columns[kk])
		YY.append(1)
	print(sfs1.k_score_)

	#Barplot for the dependent variable
	fig = plt.figure(0)
	plt.bar(XX,YY,align='center', alpha=0.5,color=colors)
	plt.xlabel('Feature Selection')
	plt.ylabel('RANK')
	plt.title("Feature Selection BY KNN");
	fig.savefig('results/KNNFeatureSelection.png') 	
	plt.pause(5)
	plt.show(block=False)
	plt.close()
    


	X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.25)
	knn.fit(X_train, y_train)
	y_pred = knn.predict(X_test)
	
	mse=mean_squared_error(y_test, y_pred)
	mae=mean_absolute_error(y_test, y_pred)
	r2=r2_score(y_test, y_pred)
	
	print("------------------------------------------------------------------")	
	print("MSE VALUE FOR KNN IS %f "  % mse)
	print("MAE VALUE FOR KNN IS %f "  % mae)
	print("R-SQUARED VALUE FOR KNN IS %f "  % r2)
	rms = np.sqrt(mean_squared_error(y_test,y_pred))
	print("RMSE VALUE FOR KNN IS %f "  % rms)
	ac=accuracy_score(y_test,y_pred)
	print ("ACCURACY VALUE KNN IS %f" % ac)
	print("------------------------------------------------------------------")	

	result2=open("results/resultKNN.csv","w")
	result2.write("ID,Predicted Value" + "\n")
	for j in range(len(y_pred)):
	    result2.write(str(j+1) + "," + str(y_pred[j]) + "\n")
	result2.close()


	result2=open('results/KNNMetrics.csv', 'w')
	result2.write("Parameter,Value" + "\n")
	result2.write("MSE" + "," +str(mse) + "\n")
	result2.write("MAE" + "," +str(mae) + "\n")
	result2.write("R-SQUARED" + "," +str(r2) + "\n")
	result2.write("RMSE" + "," +str(rms) + "\n")
	result2.write("ACCURACY" + "," +str(ac) + "\n")
	result2.close()
	
	
	df =  pd.read_csv('results/KNNMetrics.csv')
	acc = df["Value"]
	alc = df["Parameter"]
	colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#8c564b"]
	explode = (0.1, 0, 0, 0, 0)  
	
	fig = plt.figure()
	plt.bar(alc, acc,color=colors)
	plt.xlabel('Parameter')
	plt.ylabel('Value')
	plt.title('KNN Metrics Value')
	fig.savefig('results/KNNMetricsValue.png') 
	plt.pause(5)
	plt.show(block=False)
	plt.close()

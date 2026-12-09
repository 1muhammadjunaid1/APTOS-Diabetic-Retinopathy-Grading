from sklearn.metrics import accuracy_score,f1_score,cohen_kappa_score,precision_recall_fscore_support
def metrics(y,p): return {'accuracy':accuracy_score(y,p),'quadratic_weighted_kappa':cohen_kappa_score(y,p,weights='quadratic'),'macro_f1':f1_score(y,p,average='macro',zero_division=0)}
def per_class(y,p):
    a=precision_recall_fscore_support(y,p,labels=[0,1,2,3,4],zero_division=0)
    return [{'grade':i,'precision':a[0][i],'recall':a[1][i],'f1':a[2][i]} for i in range(5)]

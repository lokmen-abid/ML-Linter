from sklearn.model_selection import train_test_split, KFold

X_tr, X_te = train_test_split([1, 2, 3, 4], test_size=0.5)   # alerte
cv = KFold(n_splits=2, shuffle=True)                          # alerte
cv2 = KFold(n_splits=2)                                       # rien
ok = train_test_split([1, 2, 3, 4], random_state=0)          # rien
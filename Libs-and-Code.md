# Bibliotecas no **cam.py**

* opencv2 

       Biblioteca para trabalhar com visão computacional e processamento de imagens.
* os
    
      Biblioteca da própria API do python, utlizada para gerenciamento e acesso
      de arquivos no Sistema Operacional em questão.

# Documentação do Código.
     
* Captura de Câmera

       cam = cv.VideoCapture(0)

* Reconhecedor de Faces
    
       classifier = cv.CascadeClassifier(f"{cv.haarcascades}{os.sep}haarcascade_frontalface_alt2.xml")

* Carregando um conjunto de Imagens
 
       dataframe = config.load_dataframe()

* Separando os dados de **treino** e **teste**

        X_train, X_test, y_train, y_test = config.train_test(dataframe)

* Utilizando o Modelo **PCA - Principal Component de Analysis**
 
        pca = config.pca_model(X_train)
        X_train = pca.transform(X_train)
        X_test  = pca.transform(X_test)

* Treinamento com o Algoritmo KNN - K Nearest Neighbor
           
        knn = config.knn(X_train, y_train)

* Definindo o Label para cada classe
    
        label = {
            0: "Sem mascara",
            1: "Com mascara"
        }

* Todo o processamento de Abrir a Webcam e fazer a captura
       
       while True:
           status, frame = cam.read()

           if not status:
               break

           if cv.waitKey(1) & 0xff == ord('q'):
                 break
    
           gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    
           faces = classifier.detectMultiScale(gray)

           for x,y,w,h in faces:
                  gray_face = gray[y:y+h, x:x+w]

           if gray_face.shape[0] >= 200 and gray_face.shape[1] >= 200:
                       gray_face = cv.resize(gray_face, (160,160))
                       vector = pca.transform([gray_face.flatten()])
                       pred = knn.predict(vector)[0]
                       classification = label[pred]

                       if pred == 0:
                            cv.rectangle(frame, (x,y), (x+w, y+h), (0,0,255), 3)
                            print("\a")
                       elif pred == 1:
                            cv.rectangle(frame, (x,y), (x+w, y+h), (0,255,0), 3)
            
                       cv.putText(frame, classification, (x - 20,y + h + 50), cv.FONT_HERSHEY_SIMPLEX, 0.5, (255,0,0), 2, cv.LINE_AA)
                       cv.putText(frame, f"{len(faces)} rostos identificados",(20,20), cv.FONT_HERSHEY_SIMPLEX, 0.5, (255,0,0), 2, cv.LINE_AA)

       cv.imshow("Cam", frame)
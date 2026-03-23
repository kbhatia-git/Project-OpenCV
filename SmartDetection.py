import cv2 as cv 

face_cascade = cv.CascadeClassifier("Haar Cascades\haarcascade_frontalface_default.xml")
eyes_cascade = cv.CascadeClassifier("Haar Cascades\haarcascade_eye.xml")
smile_cascade = cv.CascadeClassifier("Haar Cascades\haarcascade_smile.xml")


cap = cv.VideoCapture(0)

while True:

    ret,frame = cap.read()
    
    gray = cv.cvtColor(frame,cv.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray,1.1,10)
    
    for(x,y,w,h) in faces:
        cv.rectangle(frame,(x,y),(x+w,y+h),(255,0,0),2)

    roi_gray = gray[y:y+h,x:x+w] #region of interest

    eyes = eyes_cascade.detectMultiScale(roi_gray,1.1,10)
    if len(eyes)>0 :
        cv.putText(frame,"Eyes Detected",(x,y-50),cv.FONT_HERSHEY_SIMPLEX,0.6,(0,0,255),1)

    smile = smile_cascade.detectMultiScale(roi_gray,1.7,20)
    if len(smile)>0 :
        cv.putText(frame,"Happy",(x,y-30),cv.FONT_HERSHEY_SIMPLEX,0.6,(0,0,255),1)
    else:
        cv.putText(frame,"Neutral",(x,y-30),cv.FONT_HERSHEY_SIMPLEX,0.6,(0,0,255),1)

    cv.imshow("Smart Face Detector by Kartik",frame)
    if cv.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv.destroyAllWindows()

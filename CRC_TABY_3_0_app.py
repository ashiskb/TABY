'''
CRC TABY 3.0
Initial commit by : ashiskb

'''

from PyQt5 import QtWidgets, QtCore
from PyQt5.QtWidgets import (QApplication, QWidget, QDesktopWidget, 
                            QMainWindow,QHBoxLayout, QVBoxLayout)
from PyQt5.QtCore import QPoint
from pyqtgraph import PlotWidget, plot
import pyqtgraph as pg
import sys  # We need sys so that we can pass argv to QApplication
import os
from random import randint
from CRC_TABY_1_0 import Ui_Dialog
from datetime import datetime

import cv2
from pathlib import Path
import random

import numpy as np
from tensorflow.keras.models import load_model
# GPU config if using gpu then uncomment following lines
import tensorflow as tf
import matplotlib.pyplot as plt
gpus = tf.config.experimental.list_physical_devices('GPU')
tf.config.experimental.set_memory_growth(gpus[0], True)



class MainWindow(QMainWindow):

    def __init__(self, *args, **kwargs):
        super(MainWindow, self).__init__(*args, **kwargs)
        self.preview_screen = QApplication.primaryScreen().grabWindow(0)
        print("List of available screens...")
        print(QApplication.screens())
        self.ui = Ui_Dialog()
        self.ui.setupUi(self)
	
	#Some window properties/flags I played with. It was fun!
        self.setWindowFlags(
                    QtCore.Qt.Window |
                    QtCore.Qt.CustomizeWindowHint |
                    QtCore.Qt.WindowTitleHint |
                    QtCore.Qt.WindowCloseButtonHint |
                    QtCore.Qt.WindowStaysOnTopHint     #always on top
                )
        
	#BoxLayout
        layout = QVBoxLayout()
        self.graphWidget = pg.PlotWidget()
        layout.addWidget(self.ui.lbl_message)
        layout.addWidget(self.graphWidget)

        widget = QWidget()
        widget.setLayout(layout)
	

        #self.setCentralWidget(self.graphWidget)
        self.setCentralWidget(widget)

        self.class_names = ['Boredom', 'Engagement', 'Confusion', 'Frustration']
        self.img_width = 299
        self.img_height = 299

        print("Loading the DaiSEE model...")
        model_dir = "Models/"
        model_name = 'Xception_on_DAiSEE.h5'
        self.ER_model = load_model(f"{str(model_dir)}/{str(model_name)}")
        print("Done.")

        self.list_of_recommendations = ["Joke time!", "Time for a break!", "Revisit topic",
                                        "Ask a student", "Pop-Quiz?", "Use examples/demonstrations",
                                        "Encourage group discussion"]

        self.positive_reinforcement_flag = False
        self.prf_list = list() #list of positive_reinforcement_flags accrued
        self.recommendation = ""
        self.message = ""
        self.x = [0] * 1  #list(range(100))  # 100 time points
        self.y = [0] * 1 #[randint(0,100) for _ in range(100)]  # 100 data points

        self.graphWidget.setBackground('w')

        self.pen = pg.mkPen(color=(0, 0, 255),width=10, stye=QtCore.Qt.DashLine)
        self.data_line =  self.graphWidget.plot(self.x, self.y, pen=self.pen)

        self.ui.lbl_message.setText("")
        #p = self.geometry().bottomLeft() - QPoint(100, 100)
        #self.ui.lbl_message.move(p)

        self.TS = 0 #Timestamp 0th second
        self.timer = QtCore.QTimer()
        self.timer.setInterval(1000)
        self.timer.timeout.connect(self.update_plot_data)
        self.timer.start()


    def save_screenshot_plus_detect_faces(self):
        now = datetime.now()
        date_time = now.strftime("%Y-%m-%d %H-%M-%S")
        image_path = 'screenshots/'+date_time+".png"
        print("Saving screenshot...%s"%(date_time))
        self.preview_screen = QApplication.primaryScreen().grabWindow(0)
        self.preview_screen.save(image_path)

        #Detecting faces
        #print("Detecting faces in the screenshot...")
        image = cv2.imread(image_path)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        faceCascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        faces = faceCascade.detectMultiScale(
                                                gray,
                                                scaleFactor=1.3,
                                                minNeighbors=3,
                                                minSize=(30, 30)
                                            )
        #print("Found {0} Faces!".format(len(faces)))
        num_detected = len(faces)
        #for (x, y, w, h) in faces:
        #    cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)

        #cv2.imwrite(image_path+'_faces_detected.png', image)

        #Cropping faces into images
        head_tail = os.path.split(image_path)
        image_dir = head_tail[0]
        ROI_number = 0
        for (x,y,w,h) in faces:
            ROI = image[y:y+h, x:x+w]
            cv2.imwrite(image_dir+'/'+'TS_{}_ROI_{}.jpg'.format(self.TS, ROI_number), ROI)
            ROI_number += 1
        
        #print("Done")

        #Now evaluate on the TS_* images
        print("Detecting level of engagement...")
        y = np.zeros((4,1))
        for ri in np.arange(ROI_number):
            roi_image = tf.io.read_file(image_dir+'/'+'TS_{}_ROI_{}.jpg'.format(self.TS,ri))
            roi_image = tf.io.decode_jpeg(contents=roi_image, channels=3)
            roi_image = tf.image.convert_image_dtype(image=roi_image, dtype=tf.float32)
            roi_image = tf.image.resize(images=roi_image,
                            size=[self.img_width, self.img_height],
                            method=tf.image.ResizeMethod.BILINEAR
#                            antialias=True)
                        )
            roi_image = tf.reshape(roi_image,
                                [1,self.img_width,self.img_height,3]) #Reshaped it to (1,299,299,3)
            result = self.ER_model.predict(roi_image,batch_size=1,steps=1)


            for i in np.arange(4):
                y[i] += np.argmax(result[i],axis=1)
            

            #print('Prediction on '+image_dir+'/'+'TS_{}_ROI_{}.jpg'.format(self.TS,ri))
            #print(result)
        #print("Done")
        
        #Classroom engagement score now
        if num_detected != 0 and sum(y) != 0:
            engagement_score = y[1]/sum(y)
            engagement_score = engagement_score[0]
        else:
            engagement_score = 0
        print("Engagement score = %f"%(engagement_score))
        if len(self.x)>=100:
            self.x = self.x[1:] #remove first point
            self.y = self.y[1:]
        self.x.append(self.TS)
        self.y.append(engagement_score)
        #print(self.x)
        #print(self.y)
        self.data_line.setData(self.x, self.y)

        if len(self.x)>=5:
            last_5_engagement_scores = self.y[-5:]
            self.positive_reinforcement_flag = all(i <= j for i,j in zip(last_5_engagement_scores,
                                                                         last_5_engagement_scores[1:]))
        #print(self.positive_reinforcement_flag)
        if self.positive_reinforcement_flag==True:
            self.graphWidget.setBackground('g')
            self.message = "Nice work!"
            self.ui.lbl_message.setText(self.message)
            self.ui.lbl_message.adjustSize()
            #p = self.geometry().bottomLeft() - QPoint(100, 100)
            #self.ui.lbl_message.move(p)
        else:
            self.graphWidget.setBackground('w')



        self.prf_list.append(self.positive_reinforcement_flag)

        if len(self.prf_list)>=5:
            if not any(self.prf_list[-5:]):
                ri = random.randint(0,len(self.list_of_recommendations)-1)
                self.recommendation = self.list_of_recommendations[ri]
                self.ui.lbl_message.setText(self.recommendation)
                self.ui.lbl_message.adjustSize()
                self.prf_list = self.prf_list[5:] #remove the last 10
            else:
                self.recommendation = ""

        else:
            self.recommendation = ""

                


    def update_plot_data(self):

        self.TS += 1 #increment timestamp

        self.save_screenshot_plus_detect_faces()


    def move_to_bottom_of_screen(self):
        ag = QDesktopWidget().availableGeometry()
        sg = QDesktopWidget().screenGeometry()

        widget = self.geometry()
        #x = ag.width() - widget.width()
        x = 0
        y = 2 * ag.height() - sg.height() - widget.height()
        self.move(x, y)

app = QApplication(sys.argv)
app.setStyle('Windows')
w = MainWindow()
w.setWindowOpacity(0.75)
w.move_to_bottom_of_screen()
w.show()
sys.exit(app.exec_())


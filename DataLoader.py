import numpy as np
import os
from scipy import misc
import math
import DataAugmnenter as da

#######################################################################################################################


def readFile(directory,fileName):
    filePath = os.path.join(directory, fileName)

    people = []
    c = 0
    with open(filePath, 'rb') as imageNameFile:
        imageName_Arr = []
        label_Arr = []
        personID_Arr = []

        for line in imageNameFile.readlines():
            words = line.strip().split()
            imageName_Arr.append(words[0].decode('utf-8'))
            personID_Arr.append(int(words[1]))
            label_Arr.append(int(words[2]))

    return imageName_Arr, personID_Arr, label_Arr



def getData_Img_Label(directory, imageName_Arr, personID_Arr, label_Arr, test_person_start, test_person_end ):

    train_images=[]
    train_labels=[]
    test_images=[]
    test_labels=[]

    channel = 1
#    directory = "G:/My Drive/DATASETS/Expression/ISED/Cropped"
#    directory = "G:/My Drive/DATASETS/Expression/MMI_MInsu/MMI_EYE_Rotation_150x110"

    height = 48
    weight = 48

    k=0

    for count in range (0, len(personID_Arr)):
        currimgname = imageName_Arr[count]
        currPID     = personID_Arr[count]
        currlabel   = label_Arr[count]

        img = loadImage(directory, currimgname, channel, height, weight)

        if currPID>=test_person_start and currPID<=test_person_end:
            test_images.append(img)
            test_labels.append(currlabel)
        else:
            train_images.append(img)
            train_labels.append(currlabel)
    count=count+1

    trn_img_arr = np.array(train_images)
    trn_lbl_arr = np.array(train_labels)
    tst_img_arr = np.array(test_images)
    tst_lbl_arr = np.array(test_labels)

    return trn_img_arr, trn_lbl_arr, tst_img_arr, tst_lbl_arr



def loadImage(directory, imgname, channel, height, weight):

    fileName = os.path.join(directory, imgname)

    if channel == 3:
        image = misc.imread(fileName)
    else:
        image = misc.imread(fileName, flatten=True)

    image.flatten()

    #image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    image = misc.imresize(image, (height, weight))
#    image = np.reshape(image, (height, height, 1))
    image = image.astype(np.float64)
    image = image / 255.0

    img1D = []
    for h in range (0,height):
        for w in range(0, weight):
            img1D.append(image [h,w])

    return img1D




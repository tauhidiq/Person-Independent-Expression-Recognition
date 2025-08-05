# from datetime import timedelta
# from scipy.stats import bernoulli
# from sklearn.externals import joblib
# from sklearn.metrics import confusion_matrix
# import gzip
# import itertools
# import matplotlib.pyplot as plt
# import numpy as np
# import math
# import os
# import tensorflow as tf
# import time
#
# import DataLoader as dl
# #
# #
# #directory = "G:/My Drive/DATASETS/Expression/ISED/Cropped"
# directory = "G:/My Drive/DATASETS/Expression/MMI_MInsu/MMI_EYE_Rotation_150x110"
# fileName = "list.txt"
#
# #Read File
# imageName_Arr, personID_Arr, label_Arr = dl.readFile(directory=directory, fileName=fileName)
#
# noOfFolds = 10
# if personID_Arr[0]==0:
#     noOfPeople = np.amax(personID_Arr)+1
# else:
#     noOfPeople = np.amax(personID_Arr)
# num_classes = np.amax(label_Arr)+1
# foldSize = math.ceil((noOfPeople/noOfFolds))
# results = []
#
#
#
# # We know that images are 48 pixels in each dimension..................................
# in_height = 48
# in_width = 48
#
# # Images are stored in one-dimensional arrays of this length
# image_size_flat = in_height * in_width
#
# # Tuple with height and width of images used to reshape arrays
# image_shape = (in_height, in_width)
#
#
# # Number of colour channels for the images: 1 channel for gray-scale
# # Channels mean number of primary colors
# num_channels = 1
#
#
# # Placeholder variables...................................................................
#
# # Placeholder variable for the input images
# x = tf.placeholder(tf.float32, shape=[None, image_size_flat])
#
# # Reshape 'x'
# x_image = tf.reshape(x, shape=[-1, in_height, in_width, num_channels])
#
# # Placeholder variable for the true labels associated with the images
# y_true = tf.placeholder(tf.float32, shape=[None, num_classes])
#
# # We could also have a placeholder variable for the class-number,
# # but we will instead calculate it using argmax
# y_true_cls = tf.argmax(y_true, dimension=1)
#
#
#
#
# def dense_to_one_hot(labels_dense, num_classes):
#     num_labels = len(labels_dense)
#     index_offset = np.arange(num_labels) * num_classes
#     labels_one_hot = np.zeros((num_labels, num_classes))
#     labels_one_hot.flat[index_offset + np.ravel(labels_dense)] = 1
#     return labels_one_hot
#
#
# test_person_start = -1
# test_person_end =-1
# #Fold_calculation
# for kfold in range(0, noOfFolds):
#
#     if test_person_end < noOfPeople:
#         if kfold == noOfFolds-1:
#             test_person_start = (kfold * foldSize)
#             test_person_end = noOfPeople
#         else:
#             test_person_start = kfold * foldSize
#             test_person_end = ((kfold+1) * foldSize)-1
#             if test_person_end>noOfPeople:
#                 test_person_end=noOfPeople
#
#
#     data_train_images, data_train_labels, data_test_images, data_test_labels = dl.getData_Img_Label(imageName_Arr,
#                                                                                                     personID_Arr,
#                                                                                                     label_Arr,
#                                                                                                     test_person_start,
#                                                                                                     test_person_end)
#
#
#     # Call function dense_to_one_hot()
#     data_train_labels = dense_to_one_hot(labels_dense=data_train_labels, num_classes=num_classes)
#     data_test_labels = dense_to_one_hot(labels_dense=data_test_labels, num_classes=num_classes)
#
#     print("Size of:")
#     print("- Training-set:\t\t{}".format(len(data_train_images)))
#     print("- Test-set:\t\t{}".format(len(data_test_images)))
#
#     # print data_test_cls
#     data_test_cls = np.argmax(data_test_labels, axis=1)
#
#     # TensorFlow session
#     # Verify your GPU - Find out which device is use
#     session = tf.Session(config=tf.ConfigProto(log_device_placement=True))
#
#     # initialize all the variables for the TensorFlow graph
#     session.run(tf.global_variables_initializer())
#
#     # Training
#     print("Starting Training:::  Fold - " + str(kfold))
#     training(num_iterations=500)
#     #Testing
#     accuracy_fold = test(show_example_errors=False,
#                          show_confusion_matrix=False)
#     results.append(accuracy_fold)
#     print("Accuracy on Test-Set:::  Fold - " + str(kfold) + "---> " + str(accuracy_fold))
#
#     session.close()
#
#
# #Print final results:
# print("--- --- --- --- --- --- ---")
# print("Summary Results ---")
# for i in range(len(results)):
#         print("Fold - " + str(i) + "---> " + str(results[i]))
#
# results = np.array(results)
# print("Final Classification Result: ")
# print("Minimum: " + str(np.amin(results)))
# print("Maximum: " + str(np.amax(results)))
# print("Average: " + str(np.mean(results)))
#

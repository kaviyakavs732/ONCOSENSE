import tensorflow as tf

model = tf.keras.models.load_model("ml_model/breast_cancer_cnn_final.h5")

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]

tflite_model = converter.convert()

open("ml_model/breast_cancer_cnn.tflite", "wb").write(tflite_model)

print("Done! TFLite Ready!")
import tensorflow as tf
import tf2onnx

model = tf.keras.models.load_model("ml_model/breast_cancer_cnn_final.h5")

spec = (tf.TensorSpec((None, 224, 224, 3), tf.float32, name="input"),)
model_proto, _ = tf2onnx.convert.from_keras(model, input_signature=spec, opset=13)

open("ml_model/breast_cancer_cnn.onnx", "wb").write(model_proto.SerializeToString())
print("Done! ONNX Ready!")
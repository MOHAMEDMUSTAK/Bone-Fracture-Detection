import tensorflow as tf

print("TensorFlow version:", tf.__version__)

model = tf.keras.models.load_model("bone_fracture_multitask.keras")

print("Model loaded successfully")

model.summary()
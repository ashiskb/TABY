'''
Check if your current python venv (virtual environment) supports GPU hardware equipped to this node.
'''
import tensorflow as tf

sess = tf.Session(config=tf.ConfigProto(log_device_placement=True))
print("Check complete============================")
print("At the very last line or around that line you are expected to see the listing of GPU hardware in your computer, and the metric called \"Compute Capability\"")

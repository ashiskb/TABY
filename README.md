# TABY:: Teaching Assistant Bot for You

Face biometric based technology has received a lot of criticism related to privacy issues and possible embedded biases leading to racism, sexism, and other societal challenges. New research is beginning to indicate that the critics may have been wrong. A recently released report by the National Institute of Standards and Technology (NIST) examined the accuracy of such algorithms across different demographic groups and found otherwise (NIST, 2020). In our project, we plan to first use the face biometrics to solve a problem that instructors and students face in remote classrooms that leverage video conferencing technologies. One of the challenges that instructors are experiencing with this new mode of remote teaching is the inability to ‘read the room’ and interface with students’ facial expressions, body language, and other overt verbal or non-verbal forms of communication. We are developing an Artificial Intelligence (AI) backed platform on top of a commercially available video conferencing tool, Zoom to help the instructors ‘read’ their students’ expressions. We do this by leveraging facial landmark detection followed by a generalizable recurrent neural network-based event categorization method that we design and develop will measure the level of attention of the attendees. In this talk, we will present preliminary findings including the data collection, processing, platform integration and also outline some pedagogical strategies that could be recommended through AI in the pedagogical dashboard so to benefit instructors to be more engaging in teaching.



## Pre-requisite for running this project
1. Operating system, either MacOS 11+, or Ubuntu 18.04 
2. Construct a virtual environment with the given by the "requirements.txt" file. Be sure to do the following:
	```
	pip install -r requirements
	```
3. Download the model files from the "DOWNLOAD_LINKs" file:
	a. Xception_on_DAiSEE_fc.h5 (83M)
	b. Xception_on_DAiSEE_finetune_fc.h5 (109M)
	c.  Xception_on_DAiSEE_finetune.h5 (107M)
	d. Xception_on_DAiSEE.h5 (81M)

## Running the project app
```
python CRC_TABY_3_0_app.py
```

This will take a screenshot (currently every second) and pass it to the model for prediction. The results will be populated in the app screen, that we call the TABY dashboard.

![image](figs/TABY_in_action_1.png)

The dashboard app computes a classroom "engagement_score" based on the face-based prediction outputs by the model. If last 5 engagement scores follow monotone ascending sequence, the positive reinforcement flag will be set and the dashboard will turn green to praise the instructor/speaker noting "Nice work!" during the presentation.

Otherwise, the dashboard recommends (currently pull randomly from a list of tasks meaning to encourage engagements/participations by the audience. Future work/@TODO: develop machine learning model for the recommendations. Here are the tasks:

1. "Joke time!",
2.  "Time for a break!", 
3. "Revisit topic",
4. "Ask a student", 
5. "Pop-Quiz?", 
6. "Use examples/demonstrations",
7. "Encourage group discussion"

## Frequently Asked Questions
1. In MacOS, I can't run the project. I have Python 3.9 installed. 
	**Answer**: The project is not cool enough yet to support Python 3.9. You need to revert back to 3.8. Here how it can be accomplished: 
```
brew install python@3.8
```
```
brew unlink python@3.9
```
```	
brew unlink python@3.8
```	
```
brew link python@3.8
```

2. I am getting the following error during the execution:
```
Traceback (most recent call last):
  File "train.py", line 148, in <module>
    main(args.weight_dir, args.numpy_dir, args.out_dir, finetune=True)
  File "train.py", line 88, in main
    model = get_model(weight_dir, out_dir, fullyconnected, finetune)
  File "train.py", line 38, in get_model
    base_model = load_model(str(out_dir) + "/Xception_on_DAiSEE.h5")
  File "/home/ashis/venv-crc-tab/lib/python3.7/site-packages/tensorflow_core/python/keras/saving/save.py", line 143, in load_model
    return hdf5_format.load_model_from_hdf5(filepath, custom_objects, compile)
  File "/home/ashis/venv-crc-tab/lib/python3.7/site-packages/tensorflow_core/python/keras/saving/hdf5_format.py", line 160, in load_model_from_hdf5
    model_config = json.loads(model_config.decode('utf-8'))
AttributeError: 'str' object has no attribute 'decode'
```
Answer: Solution is removing all occurences of .decode('utf-8') from tensorflow/python/keras/saving/hdf5_format.py allows me to load Keras models as before.

Here is the url of the file to edit,(Multiple occurences are possible, please remove all) 
```
/home/ashis/venv-crc-tab/lib/python3.7/site-packages/tensorflow_core/python/keras/saving/hdf5_format.py
```

## References
1. DAiSEE dataset. [Link](https://iith.ac.in/~daisee-dataset/)
2. EduMeet : one early solution to engagement detection using the DAiSEE data. [EduMeet Project](https://github.com/yogesh-kamat/EduMeet).
3. Face detection using Haar-cascade classifier in OpenCV. [Link to project](https://docs.opencv.org/3.4/db/d28/tutorial_cascade_classifier.html)

## Acknowledgements

This material is based upon work supported by National Science Foundation under Grant No. NSF 2329919.
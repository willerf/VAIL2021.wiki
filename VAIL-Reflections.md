Reflections listed below.

***
**2/8/2021 - Day 1**

I have minimal experience with Python, so I spent day 1 trying to gain a basic understanding. I installed Python and created a basic program to see how the syntax differs from C++ and Java. I also created a google colab file to see how that works as well. I have always wanted to learn Python and AI/ML and believe this program will give me the push I have been looking for. I am super excited to learn so much over the next 6 weeks! However, I am a bit nervous about workload. School has been a lot recently, so it will be a challenge balancing everything.

***
**2/9/2021 - Day 2**

Supervised learning utilizes data which has both an input and a desired output. When each training cycle is executed, the output is used in a cost function to determine how far off the model is from the desired output. When looking at an example cost function graph, it may appear to have hills and valleys. To obtain an optimal function, we must go down the hill as much as possible in a process known as gradient descent. Using partial derivates, we can calculate how a slight change in one of the weights of our function will affect the cost. Using these values, we can calculate the slope which tells us the direction in which we want to move. We can then make slight edits to our weights and repeat the process over and over again until we reach the valley-floor. Unsupervised learning is used to find relationships within data. The data provided does not have a desired output, so it instead looks for patterns within the data.

Scikit-Learn only focuses on machine learning, not manipulating or visualizing the data. Therefore, you need other libraries such as Graphviz to visualize the data. Scikit-Learn will take in data, process it, and then spit out the results to be used either through Graphviz as demonstrated in the intro_scikit_learn.ipynb file or other data analysis libraries.

***
**2/10/2021 - Day 3**

To understand what a Tensor is, it is important to understand scalars and vectors first. A scalar is a singular value denoting a magnitude, while a vector includes both a magnitude and direction. When put into unit vector form, a vector is comprised of N values where N is the number of dimensions. Therefore, in a 3 dimensional system, a vector will have 3 components for the x, y and z axis. Tensors have one additional bit where each component has R values attached to it. So in a 3 dimensional system, a rank (R) 3 tensor will have 3^3 = 27 values. When it comes to machine learning, tensors are important as they allow the data to be represented in a multi-dimensional way.

There were a few things I noticed about the computations in the tutorials. For starters, I was surprised by how little code it took to train the model in comparison to the data manipulation and set up prior. I have worked on neural network projects in the past, but they were all coded without the use of libraries in C++ and Java. When I worked in those languages, I had to manually code in mathematical formulas and algorithms to handle backpropagation and other calculations. However, with TensorFlow, everything is being done behind the scenes. So, sections which took me hours to code were minimized to a single line in these projects.

***
**2/11/2021 - Day 4**

Malaria is one of the leading causes of death around the world, primarily in Africa. The disease has had a profound effect on young children and pregnant women. Using machine learning, I hope to automate just one segment of the diagnostic process through identifying whether or not a cell has been parasitized. I have worked with this dataset in the past in other languages, and my biggest challenge has been actually prepping the data. All of the images come in different resolutions and different aspect ratios. Scikit-image will greatly simplify this process into a few lines of code. I believe that a convolutional neural network would be the best fit for this dataset. A CNN can pick up certain details from images, so it would be able to see the spots which identify them as parasitized cells.

https://www.kaggle.com/iarunava/cell-images-for-detecting-malaria

I do not think that it is ethical to track the common person in hopes of uncovering terrorists. To do so would mean giving up our everyday movements to the US government, which could be dangerous if used improperly. In other countries, we have seen the power of what extreme surveillance of citizens can do. Allowing our phones to be tracked would be one step in the direction of a dangerous future.

I also do not believe that it is ethical to steal someone else's intellectual property. No one has the right to someone else's invention. If an algorithm were invented that could help millions of people, I would hope that the inventor would not sit on something so important.

***
**2/12/2021 - Day 5**

Over the weekend, I caught up with all the material and completed the code for day 5. I was able to achieve an 85.5% accuracy rating with the kaggle sarcasm data set. One thing I noticed was that during the first few epochs the accuracy would often increase before slowly decreasing from its peak. Often the accuracy rating would rise as high as 86.5% before decreasing down to around 82%-83%. Why does this happen? Is there anyway to stop training midway through to capture the highest accuracy percentage?

***
**2/15/2021 - Day 8**

The dataset used during day 8 was the exact same dataset I used in my personal ai/ml projects in Java/C++. I was blown away by how much more simple the code was and how much more accurate the model was. In programming everything myself, I was able to achieve a peak accuracy of 94% with multiple hours of training. With Tensorflow/Keras, I was able to achieve an accuracy rating of 98% in minutes.

Code: https://github.com/willerf/VAIL2021/blob/main/handwritten_digits_full_dataset.ipynb

***
**2/16/2021 - Day 9**

When I started playing the game, I was asked to hire the most qualified employees. At first, it started slow to allow me to get the hang of things. It also showed me highly qualified yellow people and less qualified blue people. Therefore, I may have developed an implicit bias in favor of yellow people. In the follow rounds, it quickly sped up leaving little time to actually look at the qualifications of each individual. As a result, there was a higher likelihood that I would hire a yellow person as I implicitly associated yellow with qualified. The data from my hiring selections was then combined with a model from Apple and used to train a machine to do my job for me. However, it replicated my implicit biases within the data I created resulting in far more yellow people being hired even if they were less qualified than a blue individual. I thought that this game very effectively introduced machine learning in a theoretical sense.

The most common biased machine learning models I have heard about were related to skin color. Darker skin tones tend to have less detail in images, therefore facial recognition algorithms can have more trouble in identifying distinct features. Other than improving technology over time, I don't see another solution to this issue. This mainly comes from the physical constraints of the camera, so we will need better camera technology to make things more equitable.

***
**2/17/2021 - Day 10**

In a fully connected Neural Network, every single layer is fully connected to the next layer. This means that every neuron in layer one will have an attachment with every neuron in layer two, every neuron in layer two will have an attachment with every neuron in layer three and so on. However, this method is not as effective for images. A different type of network called a Convolutional Neural Network works well for images. In addition to fully connected layers, you have other types of layers. The first is a convolutional layer which acts as a filter of an image. It will scan a few pixels at a time to pull out features within the image. Then there may be a pooling layer in which the data is downsampled to reduce the amount of information while maintaining important features. There may be multiple convolutional layers and pooling layers before entering a fully connected layer which flattens the data. Then a second fully connected layer predicts the label of the image before a final fully connected layer releases the probabilities.

***
**2/18/2021 - Day 11**

During day 11, I learned how a different model can be more accurate to classifying hand written digits. The previous model achieved 98%, while the new model reached 99%. By slightly modifying either the number of neurons in certain layers or the number of convolution/pooling layers can improve the accuracy.

Code: https://github.com/willerf/VAIL2021/blob/main/MNIST_CNN.ipynb

***
**2/19/2021 - Day 12**

On day 12, I learned how to use a CNN to classify dogs and cats. I was surprised by how much the val_accuracy jumped around during each epoch. The validation accuracy went as follows: 
70% -> 81% -> 59% -> 90% -> 85%
I was also surprised by how long each epoch took. In previous models, it took around 6-12 seconds per epoch. However, due to the increased resolution of the animal pictures, it took over 2 minutes per epoch. Therefore, I had to reduce the tutorial number of 50 epochs down to 5.

Code: https://github.com/willerf/VAIL2021/blob/main/cats_vs_dogs.ipynb

***
**2/22/2021 - Day 15**

On day 15, we developed a much more complicated CNN to identify a person's gender based on an image of their face. The model included 6 convolutional layers and 4 pooling layers. My question is, how do we determine the proper number of convolutional/pooling layers for increased accuracy? Is there a mathematical way to determine what's optimal, or do we have to guess and check over and over again?

Code: https://github.com/willerf/VAIL2021/blob/main/gender_classification.ipynb

***
**2/23/2021 - Day 16**

The main advantage of the Rectified Linear activation function is that it solves the vanishing gradient problem seen with other popular activation functions like sigmoid and tanh. Those other functions which look like an S make models very sensitive around their midpoint (Around 0.5 for sigmoid and 0.0 for tanh) and very insensitive the farther away from the midpoint you go. The ReLU fixes this issue as it as a linear function for positive values. All negative values are transformed to 0 while all positive values are left as is. One use case of the ReLU activation function is in CNNs/image classification networks.

Code: https://github.com/willerf/VAIL2021/blob/main/activation_functions.ipynb

***
**2/24/2021 - Day 17**

In today's action item, we developed a model to predict whether a house was above or below the median price. While many aspects of the tutorial were repeats of past days, I really liked how simplified and thorough it was. I also learned about how a loss function demonstrates the difference between our desired result and the actual result. When graphed, it can be useful in determining whether or not our model is overfitting.

Code: https://github.com/willerf/VAIL2021/blob/main/house_prices.ipynb

***
**2/25/2021 - Day 18**

One example of how an overfit model can be detrimental is in autonomous vehicles. If a vehicle were to be trained using a closed circuit, it may simply memorize what to do when it sees specific objects. For example, because the trees, background and buildings will all be fixed, every single time a car sees one of those static items, it may use it as a reference point for it's decision. This is why it's important to test vehicles extensively in the real world in as many situations as possible.

Code: https://github.com/willerf/VAIL2021/blob/main/overfitting.ipynb

***
**2/26/2021 - Day 19**

Today, I learned how to use an autoencoder to downsample and upsample data. I find it really interesting as it can be used to effectively compress data into a more efficient format. Do most data compression techniques use machine learning such as autoencoders in their algorithms, or do they use a different method? I have always wondered how data compression algorithms work.

Code:
https://github.com/willerf/VAIL2021/blob/main/autoencoder.ipynb
https://github.com/willerf/VAIL2021/blob/main/convolutional_autoencoder.ipynb
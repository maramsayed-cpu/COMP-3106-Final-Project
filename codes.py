import numpy as np
import tensorflow as tf
import os
import csv
import json
import matplotlib.pyplot as plt
import cv2
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d

SEED = 42

tf.keras.utils.set_random_seed(SEED)

# removes unwanted lines, borders, and noise from images
# reason for function: 
# Paper borders and background noise were interfering with 
# line segmentation and causing handwriting to become too small during resizing.
def clean_image(image):

    # remove unnecessary dimensions
    # this converts the image from (h, w, 1) to just (h,w)
    # because OpenCV expects a 2D grayscale image
    image = image.squeeze()

    # convert normalized pixel values from 0-1 back to 0-255
    image_uint8 = (image * 255).astype(np.uint8)

    # separates handwriting from background by calculating 
    # threshold based on surrounding pixels
    binary = cv2.adaptiveThreshold(
        image_uint8,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        51,
        15
    )
    # find connected components
    num_components, components, stats, _ = (
        cv2.connectedComponentsWithStats(
            binary,
            connectivity=8
        )
    )

    height, width = binary.shape

    # filter out any unwanted connected components 
    for i in range(1, num_components):
        x, y, w, h, area = stats[i]
        # Remove wide paper borders
        if w > width * 0.3:
            binary[components == i] = 0
        # Remove tall paper borders
        elif h > height * 0.5:
            binary[components == i] = 0
        # Remove thin horizontal lines
        elif w > 10 * h and w > 50:
            binary[components == i] = 0
        # Remove thin vertical lines
        elif h > 10 * w and h > 50:
            binary[components == i] = 0
        # Remove tiny background specks
        elif area < 5:
            binary[components == i] = 0

    # convert back to black writing on white background 
    # with pixel values between 0 and 1
    cleaned = 1.0 - binary.astype(np.float32) / 255.0
    return cleaned

# straightens tilted handwriting to make writing as horizontal as possible
# to make it easier to separate individual lines without cutting through letters.
def deskew(image):

    image = image.squeeze()
    height, width = image.shape

    best_angle = 0
    best_score = -1
    best_image = image

    # tries 33 different rotation angles between −4 degrees and 4 degrees, 
    # increasing by 0.25 degrees each time
    for angle in np.arange(-4, 4.25, 0.25):
        # rotates image for each angle using OpenCV
        matrix = cv2.getRotationMatrix2D(
            (width / 2, height / 2),
            angle,
            1
        )

        cos = abs(matrix[0, 0])
        sin = abs(matrix[0, 1])

        new_width = int(np.ceil(width * cos + height * sin))
        new_height = int(np.ceil(height * cos + width * sin))

        matrix[0, 2] += (new_width - width) / 2
        matrix[1, 2] += (new_height - height) / 2

        rotated = cv2.warpAffine(
            image,
            matrix,
            (new_width, new_height),
            borderValue=1.0
        )

        # use horizontal projection to decide which angle is best
        # counts how many dark pixels are in each row
        # goal is to have them concentrated into particular rows
        # instead of having the dark pixels spread out throughout
        # different rows
        binary = rotated < 0.4

        projection = np.sum(binary, axis=1)

        score = np.var(projection)

        if score > best_score:

            best_score = score
            best_angle = angle
            best_image = rotated

    print("Best angle:", best_angle)

    return best_image

# separates paragraph into individual lines
def segment_lines(image, expected_lines=None):

    image = image.squeeze()

    # Identify dark pixels
    binary_image = image < 0.4

    # Count dark pixels in each row
    projection = np.sum(binary_image, axis=1)

    # Smooth the projection
    # reduces small fluctuations in the projection caused 
    # by individual letters, punctuation and noise
    projection = gaussian_filter1d(
        projection.astype(float),
        sigma=5
    )

    # Find major peaks (so potential writing lines)
    peaks, properties = find_peaks(
        projection,
        prominence=np.max(projection) * 0.15,
        distance=50
    )

    # Remove excess peaks
    if expected_lines is not None:
        if len(peaks) > expected_lines:
            prominences = properties["prominences"]
            strongest = np.argsort(
                prominences
            )[-expected_lines:]

            peaks = np.sort(peaks[strongest])

    if len(peaks) == 0:
        return []

    # Find lowest point between consecutive peaks
    # This is where it cuts the image because that 
    # row is likely to contain whitespace between lines
    boundaries = [0]

    for i in range(len(peaks) - 1):
        start = peaks[i]
        end = peaks[i + 1]
        valley = start + np.argmin(
            projection[start:end]
        )
        boundaries.append(valley)

    boundaries.append(image.shape[0])

    # Crop individual lines
    lines = []

    for i in range(len(boundaries) - 1):
        line = image[boundaries[i]:boundaries[i + 1], :]
        lines.append(line)

    return lines # list of individual images

# Convert every handwritten line into the same dimensions 
# while preserving the proportions of the handwriting
def resize_line(image, target_height=32, target_width=1024):

    image = image.squeeze()

    # Identify dark pixels
    binary = image < 0.4

    # Count dark pixels in each row
    projection = np.sum(binary, axis=1)

    # Smooth the projection
    projection = gaussian_filter1d(
        projection.astype(float),
        sigma=3
    )

    # Find the row with the most handwriting
    peak = np.argmax(projection)

    # Ignore rows with very few dark pixels
    threshold = np.max(projection) * 0.10

    top = peak
    bottom = peak

    # Move upwards from the main handwriting region
    while top > 0 and projection[top] > threshold:
        top -= 1

    # Move downwards from the main handwriting region
    while (
        bottom < len(projection) - 1
        and projection[bottom] > threshold
    ):
        bottom += 1

    # Add a margin to preserve ascenders,
    # descenders and punctuation
    margin = max(5, int((bottom - top) * 0.25))

    top = max(0, top - margin)

    bottom = min(
        image.shape[0],
        bottom + margin + 1
    )

    # Crop vertically only
    if np.max(projection) > 0:
        image = image[top:bottom, :]

    height, width = image.shape

    # Preserve aspect ratio
    scale = min(
        target_height / height,
        target_width / width
    )

    new_height = max(1, int(height * scale))
    new_width = max(1, int(width * scale))

    resized = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )

    padded = np.ones(
        (target_height, target_width),
        dtype=np.float32
    )

    y_offset = (target_height - new_height) // 2

    padded[
        y_offset:y_offset + new_height,
        :new_width
    ] = resized

    padded = np.expand_dims(padded, axis=-1)

    return padded

# creates the CNN and BiLSTM neural network
def build_model(num_classes):

    model = tf.keras.Sequential([

        tf.keras.layers.Input(shape=(32, 1024, 1)),

        # CNN
        # convolutional layers learn visual features
        # each filter learns to detect a different type of feature
        tf.keras.layers.Conv2D(
            32, (3, 3),
            activation="relu",
            padding="same"
        ),

        # max pooling reduces the spatial dimensions by 
        # selecting the maximum value from each 2 × 2 region,
        # which reduces computational cost while retaining 
        # strong feature activations
        tf.keras.layers.MaxPooling2D(
            pool_size=(2, 2)
        ),

        tf.keras.layers.Conv2D(
            64, (3, 3),
            activation="relu",
            padding="same"
        ),

        tf.keras.layers.MaxPooling2D(
            pool_size=(2, 2)
        ),

        # Convert feature maps into a sequence because
        # LSTM needs a sequence rather than a 2D
        # feature map
        tf.keras.layers.Permute((2, 1, 3)),

        tf.keras.layers.Reshape((256, 512)),

        # Reduces each time step's feature vector from 512 features to 64 learned features
        # This makes input to LSTM smaller and reduces number of trainable parameters
        tf.keras.layers.Dense(
            64, activation="relu"
        ),

        # Randomly sets 20% of the activations to zero during training, 
        # which discourages networks from relying too heavily on particular 
        # features and helps reduce overfitting. 
        # Is disabled during prediction
        tf.keras.layers.Dropout(0.2),

        # Bidirectional LSTM
        tf.keras.layers.Bidirectional(
            tf.keras.layers.LSTM(
                128,
                return_sequences=True
            )
        ),

        tf.keras.layers.Bidirectional(
            tf.keras.layers.LSTM(
                64,
                return_sequences=True
            )
        ),

        # Character logits
        tf.keras.layers.Dense(num_classes)

    ])

    return model

# calculates model's prediction loss during training
def ctc_loss(y_true, y_pred):

    y_true = tf.cast(y_true, tf.int32)
    batch_size = tf.shape(y_pred)[0]

    # Actual length of each transcript
    label_length = tf.reduce_sum(
        tf.cast(y_true != 0, tf.int32),
        axis=1
    )

    # Number of predicted time steps
    logit_length = tf.fill(
        [batch_size],
        tf.shape(y_pred)[1]
    )

    loss = tf.nn.ctc_loss(
        labels=y_true,
        logits=y_pred,
        label_length=label_length,
        logit_length=logit_length,
        logits_time_major=False,
        blank_index=0
    )

    return tf.reduce_mean(loss)

# Converts predicted character sequences into readable text
def decode_predictions(predictions, int_to_char):
    # Creates a sequence length of 256 for each image
    input_length = tf.fill([tf.shape(predictions)[0]], tf.shape(predictions)[1])
    # selects the highest-scoring character at each time step, 
    # collapses consecutive repetitions, and removes blank tokens
    decoded, _ = tf.nn.ctc_greedy_decoder(
        # transpose changes dimensions to that which tensorflow's 
        # CTC decoder expects
        inputs=tf.transpose(predictions, [1, 0, 2]),
        sequence_length=input_length,
        blank_index=0
    )
    # convert numbers into characters
    decoded = tf.sparse.to_dense(decoded[0], default_value=-1).numpy()
    # Uses my saved character dictionary to convert numerical class 
    # IDs into letters, spaces and punctuation
    return ["".join(int_to_char[v] for v in seq if v > 0)
            for seq in decoded]

# determine how different predicted text is from actual handwritten text
def edit_distance(actual, predicted):

    previous = list(range(len(predicted) + 1))

    for i, a in enumerate(actual, 1):

        current = [i]

        for j, b in enumerate(predicted, 1):

            current.append(min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (a != b)
            ))

        previous = current

    return previous[-1]

# training the model
# but now I just load the fifth model as that was the best result thus far
def learn():

    
    # LOAD PARAGRAPH TRANSCRIPTS

    with open(
        "training/paragraphs.txt",
        "r",
        encoding="utf-8"
    ) as file:

        text = file.read()

    labels = [
        label.strip()
        for label in text.split("~")
        if label.strip()
    ]

   
    # LOAD SAVED CHARACTER VOCABULARY

    with open(
        "characters_v5.json",
        "r",
        encoding="utf-8"
    ) as file:

        char_to_int = json.load(file)

    int_to_char = {
        i: char
        for char, i in char_to_int.items()
    }

    num_classes = len(char_to_int) + 1

    # LOAD TESTING PARAGRAPHS

    path_to_train = "training/images"

    test_paragraphs = [2, 14, 9]

    files = [
        file for file in os.listdir(path_to_train)
        if file.lower().endswith(".png")
    ]

    files = sorted(
        files,
        key=lambda file: int(os.path.splitext(file)[0])
    )

    assert len(files) == len(labels)

    line_images = []
    line_labels = []
    paragraph_ids = []

    for i in range(len(files)):

        # cause labels start from 1 not 0
        paragraph = i + 1

        # Skip training and validation paragraphs
        if paragraph not in test_paragraphs:
            continue

        filepath = os.path.join(
            path_to_train,
            files[i]
        )

        image = tf.keras.utils.load_img(
            filepath,
            color_mode="grayscale"
        )

        image = tf.keras.utils.img_to_array(image)

        # normalize image
        image = image / 255.0

        # Retrieve individual line transcripts
        transcripts = labels[i].splitlines()

        transcripts = [
            line.strip()
            for line in transcripts
            if line.strip()
        ]

        
        # PREPROCESS TESTING IMAGES

        # remove unwanted lines and other noise
        image = clean_image(image)
        # straighten the image
        image = deskew(image)
        # separate the paragraph into individual lines
        lines = segment_lines(
            image,
            len(transcripts)
        )

        if len(lines) != len(transcripts):

            
            print("Mismatch in paragraph ", paragraph, ": ")
            print("detected ", len(lines), " lines, ")
            print("expected ", len(transcripts))

        else: 
            line_images.extend(lines)
            line_labels.extend(transcripts)
            paragraph_ids.extend(
                [paragraph] * len(lines)
            )

            print("Paragraph", paragraph, "matched successfully")

    print("Total testing lines:", len(line_images))

    assert len(line_images) == len(line_labels)
    assert len(line_images) == 22

    
    # RESIZE AND PAD TESTING IMAGES
    
    processed_images = []

    for image in line_images:
        resized = resize_line(image)
        processed_images.append(resized)

    x_test = np.array(
        processed_images,
        dtype=np.float32
    )

   
    print("Testing paragraphs:", test_paragraphs)

    print("Testing images shape:", x_test.shape)

    assert x_test.shape == (22, 32, 1024, 1)

    
    # LOAD SAVED MODEL (currently v5)
    

    model = tf.keras.models.load_model(
        "handwriting_model_v5.keras",
        custom_objects={"ctc_loss": ctc_loss},
        compile=False
    )

    # check if number of output classes in saved model matches 
    # number of classes in saved character vocabulary
    assert model.output_shape[-1] == num_classes

    print("V5 model loaded successfully")

    # MAKE PREDICTIONS

    predictions = model.predict(x_test)

    predicted_texts = decode_predictions(
        predictions,
        int_to_char
    )


    # EVALUATE TESTING PERFORMANCE
    

    total_char_edits = 0
    total_chars = 0

    total_word_edits = 0
    total_words = 0

    for i in range(len(predicted_texts)):

        actual = line_labels[i]

        predicted = predicted_texts[i]

        # Character errors
        char_edits = edit_distance(
            actual,
            predicted
        )

        # Word errors
        word_edits = edit_distance(
            actual.split(),
            predicted.split()
        )

        # Accumulate character errors
        total_char_edits += char_edits

        total_chars += len(actual)

        # Accumulate word errors
        total_word_edits += word_edits

        total_words += len(actual.split())

        # Individual error rates
        cer = char_edits / len(actual)

        wer = word_edits / len(actual.split())

        print("Sample:", i + 1)

        print("Paragraph:", paragraph_ids[i])

        print("Actual:   ", actual)

        print("Predicted:", predicted)

        print(f"CER: {cer * 100:.2f}%")

        print(f"WER: {wer * 100:.2f}%")

        print()

    
    # OVERALL TESTING RESULTS
    

    test_cer = total_char_edits / total_chars

    test_wer = total_word_edits / total_words

    predicted_classes = np.argmax(
        predictions,
        axis=-1
    )

    blank_percentage = np.mean(
        predicted_classes == 0
    ) * 100

    
    print("FINAL TESTING RESULTS")
    

    print("Testing paragraphs:", test_paragraphs)

    print("Testing lines:", len(x_test))

    print("Total characters:", total_chars)

    print("Total character errors:", total_char_edits)

    print("Total words:", total_words)

    print("Total word errors:", total_word_edits)

    print(f"Testing CER: {test_cer * 100:.2f}%")

    print(f"Testing WER: {test_wer * 100:.2f}%")

    print(
        f"Character recognition score: "
        f"{(1 - test_cer) * 100:.2f}%"
    )

    print(f"Blank percentage: {blank_percentage:.2f}%")

    return 0

# test model on new data
def recognize_line(filepath):

    # Load saved character mapping
    with open("characters_v5.json", "r", encoding="utf-8") as file:
        char_to_int = json.load(file)

    int_to_char = {
        i: char
        for char, i in char_to_int.items()
    }

    # Load trained model
    model = tf.keras.models.load_model(
        "handwriting_model_v5.keras",
        compile=False
    )

    # Load image
    image = tf.keras.utils.load_img(
        filepath,
        color_mode="grayscale"
    )

    image = tf.keras.utils.img_to_array(image)

    # Normalize image
    image = image / 255.0

    original_image = image.copy()

    # remove unwanted borners, noise, etc.
    image = clean_image(image)
    # straighten line
    image = deskew(image)
    # resize image to the needed consistent shape
    image = resize_line(image)

    # Add batch dimension
    image = np.expand_dims(image, axis=0)

    print("Input shape:", image.shape)

    # Predict characters
    predictions = model.predict(image, verbose=0)

    # Decode CTC predictions
    predicted_texts = decode_predictions(
        predictions,
        int_to_char
    )

    predicted_line = predicted_texts[0]

    print("\nRecognized text:")
    print(predicted_line)

    # Display original and processed images
    fig, axes = plt.subplots(2, 1, figsize=(16, 5))

    axes[0].imshow(
        original_image.squeeze(),
        cmap="gray"
    )

    axes[0].set_title("Original handwritten line")
    axes[0].axis("off")

    axes[1].imshow(
        image[0].squeeze(),
        cmap="gray",
        vmin=0,
        vmax=1
    )

    axes[1].set_title("Prediction: " + predicted_line)
    axes[1].axis("off")

    plt.tight_layout()
    plt.show()

    return predicted_line


learn()

# test on new png sample
# recognize_line("line2.png")


import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, losses
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------
# 1. Configuration and Dataset Preparation
# ---------------------------------------------------------------------
# Parameters
BATCH_SIZE = 128
EPOCHS = 20   # Reduced for demonstration speed
CHANNEL_DIM = 128  # The "bandwidth" (number of symbols sent per image)
SNR_DB = 10    # Signal to Noise Ratio for training
LAMBDA_MI = 0.1 # Weight for Mutual Information Loss (0.0 to 1.0)

# Load CIFAR-10 Dataset (Real Implementable Dataset)
print("Loading CIFAR-10 Dataset...")
(x_train, _), (x_test, _) = keras.datasets.cifar10.load_data()

# Normalize images to [0, 1]
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

# ---------------------------------------------------------------------
# 2. Helper Functions (Channel & Math)
# ---------------------------------------------------------------------
def snr_db_to_noise_std(snr_db):
    """Converts SNR in dB to noise standard deviation."""
    snr_linear = 10 ** (snr_db / 10)
    # For normalized signals (power=1), Noise Power = 1/SNR
    noise_std = np.sqrt(1 / (2 * snr_linear)) # Factor of 2 for complex equivalent usage
    return noise_std

NOISE_STD = snr_db_to_noise_std(SNR_DB)

class AWGNChannel(layers.Layer):
    """Additive White Gaussian Noise Channel Layer."""
    def __init__(self, stddev, **kwargs):
        super(AWGNChannel, self).__init__(**kwargs)
        self.stddev = stddev

    def call(self, inputs, training=None):
        # We assume power constraint is enforced before this layer
        if training:
            noise = tf.random.normal(tf.shape(inputs), mean=0.0, stddev=self.stddev)
            return inputs + noise
        return inputs + tf.random.normal(tf.shape(inputs), mean=0.0, stddev=self.stddev)

# ---------------------------------------------------------------------
# 3. Model Definitions (Encoder, Decoder, Statistic Network)
# ---------------------------------------------------------------------

def build_encoder(channel_dim):
    """Compresses 32x32x3 image to channel_dim symbols."""
    inputs = keras.Input(shape=(32, 32, 3))
    
    # Feature Extraction
    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same', strides=2)(inputs) # 16x16
    x = layers.Conv2D(128, (3, 3), activation='relu', padding='same', strides=2)(x) # 8x8
    
    # Flatten to connect to channel bottleneck
    x = layers.Flatten()(x)
    
    # Channel Mapping (Dense) to exact bandwidth
    x = layers.Dense(channel_dim)(x)
    
    # Power Normalization (Crucial for physical channel simulation)
    # Ensures average power is 1
    mean, var = tf.nn.moments(x, axes=[1], keepdims=True)
    x_norm = (x - mean) / tf.sqrt(var + 1e-7)
    
    return keras.Model(inputs, x_norm, name="Encoder")

def build_decoder(channel_dim):
    """Reconstructs image from noisy channel symbols."""
    inputs = keras.Input(shape=(channel_dim,))
    
    # Map back to tensor shape
    x = layers.Dense(8 * 8 * 128, activation='relu')(inputs)
    x = layers.Reshape((8, 8, 128))(x)
    
    # Upsampling
    x = layers.Conv2DTranspose(64, (3, 3), activation='relu', padding='same', strides=2)(x) # 16x16
    x = layers.Conv2DTranspose(3, (3, 3), activation='sigmoid', padding='same', strides=2)(x) # 32x32
    
    return keras.Model(inputs, x, name="Decoder")

class MINEStatisticNetwork(keras.Model):
    """
    The Critic: Estimates Mutual Information between Transmitted (T) and Received (R).
    Input: Concatenated [Transmitted, Received]
    Output: Scalar score (T value from the paper)
    """
    def __init__(self, hidden_dim=256):
        super(MINEStatisticNetwork, self).__init__()
        self.dense1 = layers.Dense(hidden_dim, activation='elu')
        self.dense2 = layers.Dense(hidden_dim, activation='elu')
        self.out = layers.Dense(1)

    def call(self, t, r):
        # t: transmitted symbols, r: received symbols
        # Concatenate input pairs
        combined = tf.concat([t, r], axis=1)
        x = self.dense1(combined)
        x = self.dense2(x)
        return self.out(x)

# ---------------------------------------------------------------------
# 4. The Hybrid Trainer Class
# ---------------------------------------------------------------------

class JSCCTrainer(keras.Model):
    def __init__(self, encoder, decoder, mine_net, noise_std, lambda_mi=0.1):
        super(JSCCTrainer, self).__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.mine_net = mine_net
        self.channel = AWGNChannel(noise_std)
        self.lambda_mi = lambda_mi
        
        # Loss trackers
        self.mse_tracker = keras.metrics.Mean(name="mse")
        self.mi_tracker = keras.metrics.Mean(name="mi_est")
        self.loss_tracker = keras.metrics.Mean(name="total_loss")

    def compile(self, opt_ae, opt_mine):
        super(JSCCTrainer, self).compile()
        self.opt_ae = opt_ae
        self.opt_mine = opt_mine
        self.mse_loss_fn = losses.MeanSquaredError()

    def compute_mi_loss(self, t, r):
        """
        Compute Lower Bound of Mutual Information (DV representation).
        I(T;R) >= E_J[T(t,r)] - log(E_M[exp(T(t, r'))])
        """
        # 1. Joint samples (Transmitted, Corresponding Received)
        score_joint = self.mine_net(t, r)
        
        # 2. Marginal samples (Transmitted, Shuffled/Random Received)
        # We shuffle r within the batch to break the link between t and r
        r_shuffled = tf.random.shuffle(r)
        score_marginal = self.mine_net(t, r_shuffled)
        
        # MINE Loss = -(Mean(Joint) - Log(Mean(Exp(Marginal))))
        # We minimize loss, so we negate the MI estimate
        mi_est = tf.reduce_mean(score_joint) - tf.math.log(tf.reduce_mean(tf.exp(score_marginal)) + 1e-7)
        return mi_est

    def train_step(self, data):
        # Unpack data (x_train)
        if isinstance(data, tuple):
            img_in = data[0]
        else:
            img_in = data

        # --- Step 1: Train the MINE Statistic Network ---
        # We need to update MINE weights to accurately estimate MI for the *current* encoder
        with tf.GradientTape() as tape_mine:
            # Forward pass through encoder/channel (frozen for this step)
            z_tx = self.encoder(img_in, training=False) # Transmitted symbols
            z_rx = self.channel(z_tx, training=True)    # Received symbols
            
            # MINE maximization (Minimize negative MI)
            # Note: We want to MAXIMIZE MI, so the Critic minimizes -MI
            mi_score = self.compute_mi_loss(z_tx, z_rx)
            mine_loss = -mi_score 
            
        grads_mine = tape_mine.gradient(mine_loss, self.mine_net.trainable_weights)
        self.opt_mine.apply_gradients(zip(grads_mine, self.mine_net.trainable_weights))

        # --- Step 2: Train the Autoencoder (Encoder + Decoder) ---
        with tf.GradientTape() as tape_ae:
            z_tx = self.encoder(img_in, training=True)
            z_rx = self.channel(z_tx, training=True)
            img_out = self.decoder(z_rx, training=True)
            
            # 1. Reconstruction Loss (MSE)
            mse_loss = self.mse_loss_fn(img_in, img_out)
            
            # 2. Mutual Information Loss (from updated MINE net)
            # Encoder wants to MAXIMIZE MI, so it minimizes -MI
            # The MINE net is frozen here
            mi_est = self.compute_mi_loss(z_tx, z_rx)
            
            # Total Hybrid Loss
            # We want high MI (negative term) and low MSE (positive term)
            total_loss = mse_loss - (self.lambda_mi * mi_est)

        grads_ae = tape_ae.gradient(total_loss, self.encoder.trainable_weights + self.decoder.trainable_weights)
        self.opt_ae.apply_gradients(zip(grads_ae, self.encoder.trainable_weights + self.decoder.trainable_weights))

        # Update metrics
        self.mse_tracker.update_state(mse_loss)
        self.mi_tracker.update_state(mi_est)
        self.loss_tracker.update_state(total_loss)
        
        return {
            "loss": self.loss_tracker.result(),
            "mse": self.mse_tracker.result(),
            "mi_est": self.mi_tracker.result()
        }

    def call(self, inputs):
        # For inference
        z = self.encoder(inputs)
        z_noisy = self.channel(z)
        return self.decoder(z_noisy)

# ---------------------------------------------------------------------
# 5. Execution
# ---------------------------------------------------------------------

# Initialize Sub-models
encoder = build_encoder(CHANNEL_DIM)
decoder = build_decoder(CHANNEL_DIM)
mine_net = MINEStatisticNetwork()

# Initialize Hybrid Trainer
# Note: We use a lower learning rate for MINE to keep estimation stable
jscc_system = JSCCTrainer(encoder, decoder, mine_net, NOISE_STD, lambda_mi=LAMBDA_MI)
jscc_system.compile(
    opt_ae=keras.optimizers.Adam(learning_rate=1e-3),
    opt_mine=keras.optimizers.Adam(learning_rate=1e-4)
)

print(f"Starting training with SNR={SNR_DB}dB...")
# Training
history = jscc_system.fit(
    x_train, 
    epochs=EPOCHS, 
    batch_size=BATCH_SIZE,
    verbose=1
)

# ---------------------------------------------------------------------
# 6. Visualization and Comparison
# ---------------------------------------------------------------------

def visualize_results(model, x_test, num_images=5):
    """Plots Original vs Reconstructed images."""
    reconstructed = model.predict(x_test[:num_images])
    
    plt.figure(figsize=(15, 5))
    for i in range(num_images):
        # Original
        ax = plt.subplot(2, num_images, i + 1)
        plt.imshow(x_test[i])
        plt.title("Original")
        plt.axis("off")
        
        # Reconstructed
        ax = plt.subplot(2, num_images, i + 1 + num_images)
        plt.imshow(reconstructed[i])
        plt.title("Rx (Noisy)")
        plt.axis("off")
    plt.tight_layout()
    plt.show()

def plot_training_history(history):
    """Plots MSE and MI over epochs."""
    mse = history.history['mse']
    mi = history.history['mi_est']
    
    fig, ax1 = plt.subplots(figsize=(10, 5))

    color = 'tab:red'
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('MSE (Lower is better)', color=color)
    ax1.plot(mse, color=color, linewidth=2, label='MSE Loss')
    ax1.tick_params(axis='y', labelcolor=color)

    ax2 = ax1.twinx() 
    color = 'tab:blue'
    ax2.set_ylabel('Estimated MI (Higher is better)', color=color)
    ax2.plot(mi, color=color, linewidth=2, linestyle='--', label='Mutual Info')
    ax2.tick_params(axis='y', labelcolor=color)

    plt.title("Info-JSCC Training Dynamics: Balancing MSE and Information Flow")
    plt.grid(True, alpha=0.3)
    plt.show()

# Execute Visualization
print("\nVisualizing Transmission Results...")
visualize_results(jscc_system, x_test)

print("\nPlotting Training Metrics...")
plot_training_history(history)
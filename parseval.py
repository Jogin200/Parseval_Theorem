
import cv2
import numpy as np
import matplotlib.pyplot as plt


def compute_fourier(image):
    # Compute the 2D Fourier Transform
    f_transform = np.fft.fft2(image)

    # Shift zero frequency to the center
    f_shift = np.fft.fftshift(f_transform)

    # Compute magnitude spectrum
    magnitude_spectrum = np.abs(f_shift)

    return f_transform, magnitude_spectrum


def compute_energy(image):
    return np.sum(np.abs(image) ** 2)


def main():

    # Load the image in grayscale
    image = cv2.imread('image.png', cv2.IMREAD_GRAYSCALE)

    if image is None:
        print("Error: Image not found!")
        return

    # Normalize pixel values
    image = image.astype(np.float32) / 255.0

    # Compute Fourier Transform
    f_transform, magnitude_spectrum = compute_fourier(image)

    # Compute energy in spatial and frequency domains
    energy_spatial = compute_energy(image)

    energy_frequency = compute_energy(f_transform) / (
        image.shape[0] * image.shape[1]
    )

    # Display results
    plt.figure(figsize=(10, 5))

    plt.subplot(1, 2, 1)
    plt.imshow(image, cmap='gray')
    plt.title('Original Image')
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.imshow(np.log(1 + magnitude_spectrum), cmap='gray')
    plt.title('Fourier Transform (Log Scale)')
    plt.axis('off')

    plt.show()

    # Print energy values
    print("Energy in spatial domain:", energy_spatial)
    print("Energy in frequency domain:", energy_frequency)

    # Check Parseval's theorem
    if np.isclose(energy_spatial, energy_frequency, atol=1e-3):
        print("Parseval's theorem holds: Energy is conserved")
    else:
        print("Parseval's theorem does not hold")


if __name__ == "__main__":
    main()

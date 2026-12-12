from PIL import Image
import io
import numpy as np
import albumentations as A
import random

def getQuantizationTablesFromPillow(low,high):
    qtables={}

    for qf in range(low,high+1):
        image=Image.fromarray(np.zeros((64,64,3),dtype=np.uint8))
        # Save once to obtain QF-specific quantization tables
        temp_buffer = io.BytesIO()
        image.save(temp_buffer, format="JPEG", quality=qf)

        temp_buffer.seek(0)
        jpeg_image = Image.open(temp_buffer)

        qtables[qf]=jpeg_image.quantization
    
    return qtables



class NoisedQt(A.ImageOnlyTransform):
    def __init__(
        self,
        subsampling="4:2:0",
        qf_range=(60, 100),
        noise_ratio=0.20,
        p=1.0,
    ):
        super().__init__(p=p)

        assert qf_range[0]<=qf_range[1]
        assert qf_range[0]<=100 and qf_range[0]>=1
        assert qf_range[1]<=100 and qf_range[1]>=1

        self.subsampling = subsampling
        self.qf_range = qf_range
        self.noise_ratio = noise_ratio
        self.quantizationTablesByQf = getQuantizationTablesFromPillow(qf_range[0],qf_range[1])

    def apply(self, img: np.ndarray, **params) -> np.ndarray:
        # Random JPEG quality factor
        qf = random.randint(*self.qf_range)

        qtables = self.quantizationTablesByQf[qf]

        # Add random noise and ceil
        noisy_qtables = []

        for table in qtables.values():
            table = np.array(table, dtype=np.float32)

            noise = np.random.uniform(
                -self.noise_ratio,
                self.noise_ratio,
                size=table.shape,
            )

            noisy_table = np.ceil(table * (1 + noise))
            noisy_table = np.clip(noisy_table, 1, 255).astype(int)

            noisy_qtables.append(noisy_table.tolist())

        image = Image.fromarray(img).convert("RGB")
        buffer = io.BytesIO()

        # Encode using noisy quantization tables
        image.save(
            buffer,
            format="JPEG",
            qtables=noisy_qtables,
            subsampling=self.subsampling,
            optimize=True,
        )

        buffer.seek(0)

        converted_image = Image.open(buffer)
        converted_image.load()

        result = np.array(converted_image)

        converted_image.close()
        buffer.close()

        return result

    def get_transform_init_args_names(self):
        return (
            "subsampling",
            "qf_range",
            "noise_ratio",
        )

if __name__=="__main__":
    transform=NoisedQt()

    image=Image.open("test.jpeg").convert("RGB")
    image=np.array(image)

    imageTransformed=transform(image=image)["image"]
    Image.fromarray(imageTransformed).save("resultNoisedQtAttack.png")

    diff=np.abs(image.astype(int)-imageTransformed.astype(int))
    print("Mean Absolute Pixel Diff:",np.mean(diff))

    Image.fromarray((diff*10).clip(0,255).astype(np.uint8)).save("diffNoisedQtAttack.png")

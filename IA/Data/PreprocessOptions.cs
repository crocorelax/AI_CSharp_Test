using TorchSharp;
using static TorchSharp.torch;
using TorchTensor = TorchSharp.torch.Tensor;
namespace IA.Data;

public class PreprocessOptions
{
    public bool ToFloat { get; set; } = true;
    public bool Normalize01 { get; set; } = true;
    public bool Resize { get; set; } = true;
    public int Width { get; set; } = 224;
    public int Height { get; set; } = 224;
    public bool Normalize { get; set; } = true;

    public TorchTensor PreprocessImage(string path)
    {
        using var img = torchvision.io.read_image(path);

        TorchTensor t = img;

        if (ToFloat)
            t = torchvision.transforms.functional.convert_image_dtype(t, ScalarType.Float32);

        if (Normalize01)
            t = t / 255.0f;

        if (Resize)
            t = torchvision.transforms.functional.resize(t, Height, Width);

        if (Normalize)
            t = NormalizeChannels(t);

        return t.detach();
    }

    public static TorchTensor NormalizeChannels(TorchTensor img)
    {
        if (img.shape[0] == 1)
            return img.repeat(3, 1, 1);

        if (img.shape[0] == 4)
            return img.narrow(0, 0, 3);

        return img;
    }
}
using TorchSharp;
using static TorchSharp.torch;
using TorchTensor = TorchSharp.torch.Tensor;

namespace IA.Data;

public class PreprocessOptions
{
    public bool ToFloat     { get; set; } = true;
    public bool Normalize01 { get; set; } = true;
    public bool Resize      { get; set; } = true;
    public int  Width       { get; set; } = 224;
    public int  Height      { get; set; } = 224;

    /// <summary>
    /// Applique la normalisation ImageNet (mean/std par canal).
    /// Nécessite que l'image soit déjà en float dans [0, 1].
    /// </summary>
    public bool Normalize { get; set; } = true;

    public TorchTensor PreprocessImage(string path)
    {
        using var raw = torchvision.io.read_image(path);

        // 1. Correction du nombre de canaux (toujours appliquée)
        //    RGBA → RGB, Grayscale → RGB
        TorchTensor t = FixChannels(raw);

        // 2. Conversion dtype uint8 → float32
        //    On fait un cast pur (.to) sans mise à l'échelle automatique.
        //    La division par 255 est gérée séparément à l'étape 3.
        if (ToFloat)
            t = t.to(ScalarType.Float32);

        // 3. Mise à l'échelle vers [0, 1]
        //    UNIQUEMENT si ToFloat est actif (sinon les valeurs sont déjà en float).
        if (Normalize01 && ToFloat)
            t = t / 255.0f;

        // 4. Redimensionnement
        if (Resize)
            t = torchvision.transforms.functional.resize(t, Height, Width);

        // 5. Normalisation ImageNet : (x - mean) / std par canal
        //    Exige d'être en float [0, 1], donc après les étapes 2 et 3.
        if (Normalize && ToFloat && Normalize01)
            t = NormalizeImageNet(t);

        return t.detach();
    }

    /// <summary>
    /// Corrige le nombre de canaux pour atteindre 3 canaux RGB :
    ///   - 1 canal (grayscale) → répète sur 3 canaux
    ///   - 4 canaux (RGBA)     → supprime le canal alpha
    ///   - 3 canaux            → inchangé
    /// </summary>
    public static TorchTensor FixChannels(TorchTensor img)
    {
        return img.shape[0] switch
        {
            1 => img.repeat(3, 1, 1),
            4 => img.narrow(0, 0, 3),
            _ => img
        };
    }

    /// <summary>
    /// Normalisation ImageNet canal par canal :
    ///   mean = [0.485, 0.456, 0.406]
    ///   std  = [0.229, 0.224, 0.225]
    /// L'image doit être en float32 dans [0, 1].
    /// </summary>
    public static TorchTensor NormalizeImageNet(TorchTensor img)
    {
        double[] means = [0.485, 0.456, 0.406];
        double[] stds  = [0.229, 0.224, 0.225];
        return torchvision.transforms.functional.normalize(img, means, stds);
    }
}

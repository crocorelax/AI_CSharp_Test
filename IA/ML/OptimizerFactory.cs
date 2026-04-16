using TorchSharp;
using static TorchSharp.torch;

namespace IA.ML;

public static class OptimizerFactory
{
    public static torch.optim.Optimizer Create(
        string name,
        torch.nn.Module model,
        double lr)
    {
        var p = model.parameters();

        return name switch
        {
            "SGD" => torch.optim.SGD(p, lr),
            "Adam" => torch.optim.Adam(p, lr),
            "RMSProp" => torch.optim.RMSProp(p, lr),
            _ => throw new Exception($"Unknown optimizer {name}")
        };
    }
}
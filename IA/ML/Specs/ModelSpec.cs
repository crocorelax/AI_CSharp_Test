using TorchSharp;
using static TorchSharp.torch;
using TorchTensor = TorchSharp.torch.Tensor;

namespace IA.ML.Specs;

public class ModelSpec
{
    public string Name { get; set; }
    public List<ParamSpec> Params { get; set; }
    public Func<Dictionary<string, object>, int, torch.nn.Module<TorchTensor, TorchTensor>> Factory { get; set; }
}
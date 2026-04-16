using IA.Data;
using IA.ML.Specs;
using TorchSharp;
using static TorchSharp.torch;
using TorchTensor = TorchSharp.torch.Tensor;

namespace IA.ML;

public static class ModelFactory
{
    public static torch.nn.Module<TorchTensor, TorchTensor> Build( string name, int numClasses, Dictionary<string, object> parameters)
    {
        var method = typeof(torchvision.models)
            .GetMethods()
            .FirstOrDefault(m => m.Name.Equals(name, StringComparison.OrdinalIgnoreCase));

        if (method == null)
            throw new Exception($"Model '{name}' not found");

        var methodParams = method.GetParameters();
        var args = new object[methodParams.Length];

        for (int i = 0; i < methodParams.Length; i++)
        {
            var p = methodParams[i];

            if (p.Name == "num_classes")
            {
                args[i] = numClasses;
                continue;
            }

            if (parameters != null && parameters.ContainsKey(p.Name))
            {
                args[i] = Convert.ChangeType(parameters[p.Name], p.ParameterType);
            }
            else if (p.HasDefaultValue)
            {
                args[i] = p.DefaultValue;
            }
            else
            {
                throw new Exception($"Missing parameter: {p.Name}");
            }
        }

        return (torch.nn.Module<TorchTensor, TorchTensor>)method.Invoke(null, args);
    }
}
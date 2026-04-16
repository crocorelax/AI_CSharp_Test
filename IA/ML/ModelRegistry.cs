using IA.ML.Specs;
using System.Reflection;
using TorchSharp;

namespace IA.ML;

public static class ModelRegistry
{
    public static List<ModelSpec> Get()
    {
        // 1. On garde les méthodes instanciables sans effort
        var methods = typeof(torchvision.models)
            .GetMethods(BindingFlags.Public | BindingFlags.Static)
            .Where(m => typeof(torch.nn.Module).IsAssignableFrom(m.ReturnType))
            .Where(m => m.GetParameters().All(p => p.HasDefaultValue || p.IsOptional))
            .ToList();

        var specs = new List<ModelSpec>();

        // Types autorisés pour l'UI (on exclut explicitement les Func/Délégués)
        var supportedTypes = new[] {
        typeof(int), typeof(long), typeof(double),
        typeof(float), typeof(bool), typeof(string)
    };

        foreach (var m in methods)
        {
            var parameters = m.GetParameters();
            var paramSpecs = new List<ParamSpec>();

            foreach (var p in parameters)
            {
                // Filtre : On ignore num_classes ET tout ce qui n'est pas un type "simple"
                if (p.Name == "num_classes") continue;

                // On vérifie si c'est un type numérique/bool/string ou un Enum
                bool isSupported = supportedTypes.Contains(p.ParameterType) || p.ParameterType.IsEnum;

                if (isSupported)
                {
                    paramSpecs.Add(new ParamSpec
                    {
                        Key = p.Name,
                        Type = MapType(p.ParameterType),
                        // On privilégie la valeur par défaut de la réflexion
                        Default = p.HasDefaultValue ? p.DefaultValue : GetDefault(p.ParameterType)
                    });
                }
                // Note : Les paramètres non supportés (comme Func) ne sont pas ajoutés à paramSpecs,
                // mais ils seront quand même gérés par la Factory grâce aux valeurs par défaut de TorchSharp.
            }

            specs.Add(new ModelSpec
            {
                Name = m.Name,
                Params = paramSpecs,
                Factory = (dict, numClasses) => ModelFactory.Build(m.Name, numClasses, dict)
            });
        }

        return specs.OrderBy(s => s.Name).ToList();
    }
    private static string MapType(Type t)
    {
        if (t == typeof(int)) return "int";
        if (t == typeof(float) || t == typeof(double)) return "float";
        if (t == typeof(bool)) return "bool";
        return "string";
    }

    private static object GetDefault(Type t)
    {
        if (t == typeof(int)) return 0;
        if (t == typeof(float) || t == typeof(double)) return 0f;
        if (t == typeof(bool)) return false;
        return null;
    }
}
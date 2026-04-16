namespace IA.ML.Specs;

public class ParamSpec
{
    public string Key { get; set; }
    public string Type { get; set; } // "int", "float", "bool"
    public object Default { get; set; }

    public double? Min { get; set; }
    public double? Max { get; set; }

    public string Description { get; set; }
}
using IA.Data;
using IA.ML;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using System;
using System.Linq;

namespace IA.Services
{
    public class OnnxInferenceService : IInferenceService
    {
        private InferenceSession _session;
        private string _inputName;
        private int[] _shape;

        public bool IsLoaded => _session != null;

        string IInferenceService.Description => throw new NotImplementedException();


        public void Load(string path)
        {
            _session = new InferenceSession(path);

            var input = _session.InputMetadata.First();
            _inputName = input.Key;
            _shape = input.Value.Dimensions.ToArray();
        }

        public string Predict(string imagePath, PreprocessOptions opt)
        {
            // We don't use opt, cause we want to use params of the onnx file, not the user's params.

            var preprocessOptions = new PreprocessOptions
            {
                ToFloat = true,
                Normalize01 = true,
                Resize = true,
                Width = _shape[3],
                Height = _shape[2],
                Normalize = true
            };

            var tensor = preprocessOptions.PreprocessImage(imagePath);

            using var input = tensor.unsqueeze(0);

            var onnxTensor = new DenseTensor<float>(
                input.data<float>().ToArray(),
                new[] { 1, _shape[1], _shape[2], _shape[3] }
            );

            using var results = _session.Run(new[]
            {
                NamedOnnxValue.CreateFromTensor(_inputName, onnxTensor)
            });

            var output = results.First().AsEnumerable<float>().ToArray();
            return Array.IndexOf(output, output.Max()).ToString();
        }
    }
}
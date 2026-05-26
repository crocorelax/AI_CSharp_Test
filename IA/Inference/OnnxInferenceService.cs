using IA.Data;
using IA.ML;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;

namespace IA.Services
{
    public class OnnxInferenceService : IInferenceService, IDisposable
    {
        private InferenceSession _session;
        private string           _inputName;
        private int[]            _shape;       // [batch, C, H, W] — peut contenir -1 (dynamique)
        private List<string>     _labels;

        public bool IsLoaded => _session != null;

        public string Description
        {
            get
            {
                if (_session == null) return "Aucun modèle ONNX chargé";

                string dims       = string.Join(" × ", _shape.Select(d => d < 0 ? "?" : d.ToString()));
                string labelInfo  = _labels != null ? $" — {_labels.Count} classe(s)" : " — sans labels";
                return $"ONNX  |  entrée : {_inputName} [{dims}]{labelInfo}";
            }
        }

        public void Load(string path)
        {
            _session?.Dispose();
            _session = new InferenceSession(path);

            var input  = _session.InputMetadata.First();
            _inputName = input.Key;
            _shape     = input.Value.Dimensions.ToArray();

            // Cherche un fichier .labels.txt du même nom à côté du .onnx
            string dir       = Path.GetDirectoryName(path) ?? Directory.GetCurrentDirectory();
            string baseName  = Path.GetFileNameWithoutExtension(path);
            string labelsPath = Path.Combine(dir, baseName + ".labels.txt");

            _labels = File.Exists(labelsPath)
                ? [.. File.ReadAllLines(labelsPath)]
                : null;
        }

        public string Predict(string imagePath, PreprocessOptions _)
        {
            // Résout les dimensions dynamiques (-1) en valeurs par défaut raisonnables
            int channels = _shape.Length > 1 && _shape[1] > 0 ? _shape[1] : 3;
            int height   = _shape.Length > 2 && _shape[2] > 0 ? _shape[2] : 224;
            int width    = _shape.Length > 3 && _shape[3] > 0 ? _shape[3] : 224;

            // On reconstruit les options depuis les métadonnées ONNX
            // (ignorer celles de l'utilisateur : le modèle impose sa forme d'entrée)
            var opt = new PreprocessOptions
            {
                ToFloat     = true,
                Normalize01 = true,
                Resize      = true,
                Width       = width,
                Height      = height,
                Normalize   = true
            };

            using var tensor = opt.PreprocessImage(imagePath);
            using var batch  = tensor.unsqueeze(0);

            var onnxTensor = new DenseTensor<float>(
                batch.data<float>().ToArray(),
                new[] { 1, channels, height, width }
            );

            using var results = _session.Run(new[]
            {
                NamedOnnxValue.CreateFromTensor(_inputName, onnxTensor)
            });

            var output   = results.First().AsEnumerable<float>().ToArray();
            int classIdx = Array.IndexOf(output, output.Max());

            return (_labels != null && classIdx < _labels.Count)
                ? _labels[classIdx]
                : classIdx.ToString();
        }

        public void Dispose()
        {
            _session?.Dispose();
            _session = null;
        }
    }
}

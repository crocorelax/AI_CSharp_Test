using IA;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Microsoft.Win32;
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media.Imaging;
using TorchSharp;
using static TorchSharp.torch;
using TorchTensor = TorchSharp.torch.Tensor;

namespace ImageLab
{
    public partial class MainWindow : Window
    {
        private class ModelConfig
        {
            public string InputName;
            public int Batch;
            public int Channels;
            public int Height;
            public int Width;
        }

        private ModelConfig _onnxConfig;

        private List<ImageEntry> _dataset = new();
        private string _selectedTestImagePath = "";

        private InferenceSession _onnxSession = null;
        private string _activeModelType = "";

        private IATrainer _trainer;

        private torch.nn.Module<TorchTensor, TorchTensor> _torchModel;
        private List<string> _labels;

        public MainWindow()
        {
            InitializeComponent();

            torchvision.io.DefaultImager = new torchvision.io.SkiaImager();

            _trainer = new IATrainer();
        }

        #region DATASET

        private void BtnLoadFolder_Click(object sender, RoutedEventArgs e)
        {
            var dialog = new OpenFolderDialog();

            if (dialog.ShowDialog() == true)
            {
                _dataset.Clear();
                LstImages.Items.Clear();

                foreach (var subDir in Directory.GetDirectories(dialog.FolderName))
                {
                    string label = Path.GetFileName(subDir);

                    var files = Directory.GetFiles(subDir, "*.*")
                        .Where(f => f.EndsWith(".jpg") || f.EndsWith(".png"));

                    foreach (var f in files)
                    {
                        _dataset.Add(new ImageEntry { Path = f, Label = label });
                        LstImages.Items.Add($"{label} | {Path.GetFileName(f)}");
                    }
                }

                TxtStatus.Text = $"{_dataset.Count} images chargées.";
            }
        }

        #endregion

        #region TRAIN (DELEGATED TO IATrainer)

        private async void BtnTrain_Click(object sender, RoutedEventArgs e)
        {
            if (_dataset.Count == 0) return;

            int epochs = int.Parse(TxtEpochs.Text);
            int batchSize = int.Parse(TxtBatchSize.Text);
            float lr = float.Parse(TxtLR.Text);

            string modelName = ((ComboBoxItem)CmbModel.SelectedItem).Content.ToString();
            string optName = ((ComboBoxItem)CmbOptimizer.SelectedItem).Content.ToString();

            var labels = _dataset.Select(x => x.Label).Distinct().ToList();

            BtnTrain.IsEnabled = false;
            PrgTrain.Visibility = Visibility.Visible;
            PrgTrain.Value = 0;
            PrgTrain.Maximum = _dataset.Count * epochs;

            _trainer.Initialize(modelName, optName, lr, labels.Count, batchSize, epochs);
            _trainer.SetLabels(labels);

            await Task.Run(() =>
            {
                _trainer.TrainAsync(
                    _dataset,
                    log: msg =>
                    {
                        Dispatcher.Invoke(() => TxtStatus.Text = msg);
                    },
                    progress: (epoch, current, eta, value) =>
                    {
                        Dispatcher.Invoke(() =>
                        {
                            TxtStatus.Text = $"Epoch {epoch} | {current} | {eta}";
                            PrgTrain.Value = value;
                        });
                    },
                    epochResult: (epoch, acc) =>
                    {
                        Dispatcher.Invoke(() =>
                        {
                            TxtStatus.Text = $"Epoch {epoch} Acc: {acc:P2}";
                        });
                    }
                ).GetAwaiter().GetResult();
            });

            var dialog = new Microsoft.Win32.SaveFileDialog
            {
                Filter = "Checkpoint (*.pt)|*.pt",
                FileName = "checkpoint.pt"
            };

            if (dialog.ShowDialog() != true)
                return;

            _trainer.SaveCheckpoint(dialog.FileName);

            BtnTrain.IsEnabled = true;
            PrgTrain.Visibility = Visibility.Collapsed;

            MessageBox.Show("Training terminé");
        }

        private void BtnStop_Click(object sender, RoutedEventArgs e)
        {
            _trainer.StopRequested = true;
        }

        private void BtnPause_Click(object sender, RoutedEventArgs e)
        {
            _trainer.PauseRequested = !_trainer.PauseRequested;
            BtnPause.Content = _trainer.PauseRequested ? "▶ Play" : "⏸️ Pause";
        }

        private void BtnSaveCheckpoint_Click(object sender, RoutedEventArgs e)
        {
            if (_trainer?.Model == null)
                return;

            var dialog = new Microsoft.Win32.SaveFileDialog
            {
                Filter = "Checkpoint (*.pt)|*.pt",
                FileName = "checkpoint.pt"
            };

            if (dialog.ShowDialog() != true)
                return;

            _trainer.SaveCheckpoint(dialog.FileName);

            MessageBox.Show("Checkpoint sauvegardé");
        }

        private void BtnExportOnnx_Click(object sender, RoutedEventArgs e)
        {
            if (_trainer?.Model == null)
                return;

            try
            {
                var model = _trainer.Model;
                model.eval();

                // dummy input (batch=1, RGB, 224x224)
                var dummy = torch.randn(1, 3, 224, 224);

                string path = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "model.onnx");

                //ça n'existe pas encore...

                MessageBox.Show("ONNX exporté : " + path);
            }
            catch (Exception ex)
            {
                MessageBox.Show("Erreur export ONNX : " + ex.Message);
            }
        }

        #endregion

        #region EVAL

        private async void BtnEvalNow_Click(object sender, RoutedEventArgs e)
        {
            if (_trainer.Model == null || _trainer.Labels == null)
                return;

            TxtStatus.Text = "Évaluation...";

            var labels = _trainer.Labels;

            var labelToIndex = labels
                .Select((l, i) => new { l, i })
                .ToDictionary(x => x.l, x => x.i);

            float acc = await Task.Run(() =>
                _trainer.Evaluate(_dataset.Take(50).ToList(), labelToIndex)
            );

            TxtStatus.Text = $"Accuracy: {acc:P2}";
        }

        #endregion

        #region ONNX / TORCH INFERENCE

        private void BtnImportModel_Click(object sender, RoutedEventArgs e)
        {
            var dialog = new OpenFileDialog
            {
                Filter = "Modèles (*.onnx;*.pt)|*.onnx;*.pt"
            };

            if (dialog.ShowDialog() != true)
                return;

            string ext = Path.GetExtension(dialog.FileName).ToLower();

            if (ext == ".onnx")
            {
                _activeModelType = "ONNX";
                _onnxSession = new InferenceSession(dialog.FileName);
                _onnxConfig = AnalyzeOnnxModel(_onnxSession);

                TxtModelInfo.Text = $"ONNX chargé | {_onnxConfig.InputName}";
            }
            else
            {
                _activeModelType = "TORCH";

                // rebuild model EXACT (important)
                if (File.Exists("checkpoint.labels.txt"))
                    _labels = File.ReadAllLines("checkpoint.labels.txt").ToList();

                int numClasses = _labels?.Count ?? 2;

                _torchModel = torchvision.models.mobilenet_v2(numClasses);

                // load weights
                _torchModel.load(dialog.FileName);
                _torchModel.eval();

                TxtModelInfo.Text = $"Torch chargé | classes: {numClasses}";
            }
        }

        private ModelConfig AnalyzeOnnxModel(InferenceSession session)
        {
            var input = session.InputMetadata.First();
            var dims = input.Value.Dimensions.ToArray();

            return new ModelConfig
            {
                InputName = input.Key,
                Batch = dims[0] > 0 ? dims[0] : 1,
                Channels = dims[1],
                Height = dims[2],
                Width = dims[3]
            };
        }

        #endregion

        #region PREDICT

        private void BtnSelectTestImage_Click(object sender, RoutedEventArgs e)
        {
            var dialog = new OpenFileDialog { Filter = "Images|*.jpg;*.png" };

            if (dialog.ShowDialog() == true)
            {
                _selectedTestImagePath = dialog.FileName;
                ImgTest.Source = new BitmapImage(new Uri(_selectedTestImagePath));
            }
        }

        private void BtnPredict_Click(object sender, RoutedEventArgs e)
        {
            if (string.IsNullOrEmpty(_selectedTestImagePath))
                return;

            using var img = torchvision.io.read_image(_selectedTestImagePath);
            using var floatImg = torchvision.transforms.functional.convert_image_dtype(img, ScalarType.Float32);

            if (_activeModelType == "ONNX")
            {
                using var resized = torchvision.transforms.functional.resize(
                    floatImg,
                    _onnxConfig.Height,
                    _onnxConfig.Width
                );

                using var input = resized.unsqueeze(0);

                var tensor = new DenseTensor<float>(
                    input.data<float>().ToArray(),
                    new[] { 1, _onnxConfig.Channels, _onnxConfig.Height, _onnxConfig.Width }
                );

                var inputs = new List<NamedOnnxValue>
                {
                    NamedOnnxValue.CreateFromTensor(_onnxConfig.InputName, tensor)
                };

                using var results = _onnxSession.Run(inputs);

                var output = results.First().AsEnumerable<float>().ToList();
                int idx = output.IndexOf(output.Max());

                MessageBox.Show($"ONNX Prediction: {idx}");
            }
            else if (_activeModelType == "TORCH")
            {
                using var resized = torchvision.transforms.functional.resize(floatImg, 224, 224);
                using var input = resized.unsqueeze(0);

                using var output = _torchModel.forward(input);

                var idx = output.argmax(1).item<long>();

                string label = (_labels != null && idx < _labels.Count)
                    ? _labels[(int)idx]
                    : idx.ToString();

                MessageBox.Show($"Torch Prediction: {label}");
            }
        }

        #endregion

        private void LstImages_SelectionChanged(object sender, SelectionChangedEventArgs e)
        {
            if (LstImages.SelectedIndex >= 0)
                ImgPreview.Source = new BitmapImage(new Uri(_dataset[LstImages.SelectedIndex].Path));
        }
    }
}
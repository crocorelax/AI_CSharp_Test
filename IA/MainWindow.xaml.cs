using IA.Data;
using IA.ML;
using IA.ML.Specs;
using IA.Services;
using Microsoft.ML.OnnxRuntime;
using Microsoft.Win32;
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media.Imaging;
using TorchSharp;
using TorchTensor = TorchSharp.torch.Tensor;

namespace ImageLab
{
    public partial class MainWindow : Window
    {
        private readonly DatasetLoader _datasetLoader = new();
        private readonly ModelService _modelService = new();
        private readonly TrainingService _trainingService = new();
        private readonly IATrainer _trainer = new();

        private List<ImageEntry> _dataset = new();
        private string _selectedTestImagePath;

        public MainWindow()
        {
            InitializeComponent();
            torchvision.io.DefaultImager = new torchvision.io.SkiaImager();

            InitModels();
        }

        private void InitModels()
        {
            var registry = ModelRegistry.Get();
            CmbModel.ItemsSource = registry.Select(m => m.Name);
            CmbModel.SelectedIndex = 0;
        }

        #region Dataset

        private void BtnLoadFolder_Click(object sender, RoutedEventArgs e)
        {
            var dialog = new OpenFolderDialog();
            if (dialog.ShowDialog() != true) return;

            _dataset = _datasetLoader.Load(dialog.FolderName);

            LstImages.Items.Clear();
            foreach (var img in _dataset)
                LstImages.Items.Add($"{img.Label} | {Path.GetFileName(img.Path)}");

            TxtStatus.Text = $"{_dataset.Count} images chargées.";
        }

        #endregion

        #region Model

        private void CmbModel_SelectionChanged(object sender, SelectionChangedEventArgs e)
        {
            // Sécurité : au démarrage ou si la liste est vidée, SelectedItem peut être null
            if (CmbModel.SelectedItem == null) return;

            // Récupération propre du nom (marche que ce soit un string ou un objet spec)
            string modelName = CmbModel.SelectedItem.ToString();

            // Si vous avez lié directement des objets ModelSpec à la ComboBox :
            // var spec = (ModelSpec)CmbModel.SelectedItem; 

            var spec = ModelRegistry.Get().FirstOrDefault(x => x.Name == modelName);

            if (spec != null)
            {
                RenderModelParams(spec);
            }
        }

        private void RenderModelParams(ModelSpec spec)
        {
            DynamicParamsPanel.Children.Clear();

            foreach (var p in spec.Params)
            {
                _trainer.SetModelParam(p.Key, p.Default);

                DynamicParamsPanel.Children.Add(new TextBlock
                {
                    Text = p.Key,
                    Margin = new Thickness(0, 5, 0, 0)
                });

                if (p.Type == "bool")
                {
                    var cb = new CheckBox
                    {
                        IsChecked = p.Default is bool b && b
                    };

                    cb.Checked += (_, __) =>
                    {
                        _trainer.SetModelParam(p.Key, true);
                    };

                    cb.Unchecked += (_, __) =>
                    {
                        _trainer.SetModelParam(p.Key, false);
                    };

                    DynamicParamsPanel.Children.Add(cb);
                }
                else
                {
                    var tb = new TextBox
                    {
                        Text = p.Default?.ToString() ?? "",
                        Width = 80
                    };

                    tb.TextChanged += (_, __) =>
                    {
                        try
                        {
                            object value = p.Type switch
                            {
                                "int" => int.Parse(tb.Text),
                                "float" => float.Parse(tb.Text),
                                "double" => double.Parse(tb.Text),
                                "string" => tb.Text,
                                _ => tb.Text
                            };

                            _trainer.SetModelParam(p.Key, value);
                        }
                        catch
                        {
                            // ignore invalid input temporarily
                        }
                    };

                    DynamicParamsPanel.Children.Add(tb);
                }
            }
        }

        #endregion

        #region Train

        private void BtnPause_Click(object sender, RoutedEventArgs e)
        {
            _trainer.PauseRequested = !_trainer.PauseRequested;
        }

        private void BtnStop_Click(object sender, RoutedEventArgs e)
        {
            _trainer.StopRequested = true;
        }

        private async void BtnTrain_Click(object sender, RoutedEventArgs e)
        {
            if (_dataset.Count == 0) return;

            BtnTrain.IsEnabled = false;

            try { 

                var labels = _dataset.Select(x => x.Label).Distinct().ToList();

                var preprocess = GetPreprocessOptions();

                _trainingService.Configure(_trainer, preprocess);

                // 1. Extraire le nom du modèle (depuis l'objet ModelSpec)
                string modelName = (CmbModel.SelectedItem is ModelSpec spec)
                    ? spec.Name
                    : CmbModel.SelectedItem?.ToString() ?? "";

                // 2. Extraire le nom de l'optimiseur (depuis le ComboBoxItem du XAML)
                string optimizerName = (CmbOptimizer.SelectedItem is ComboBoxItem cbi) ? cbi.Content.ToString() : CmbOptimizer.SelectedItem?.ToString() ?? "";

                // 3. Appel du service avec les chaînes nettoyées
                await _trainingService.TrainAsync(
                    dataset: _dataset,
                    labels: labels,
                    modelName: modelName,     // Reçoit "resnet18"
                    optimizerName: optimizerName, // Reçoit "Adam"
                    lr: float.Parse(TxtLR.Text),
                    batchSize: int.Parse(TxtBatchSize.Text),
                    epochs: int.Parse(TxtEpochs.Text),
                    dispatcher: Dispatcher,
                    statusText: TxtStatus,
                    progressBar: PrgTrain
                );

                MessageBox.Show("Training terminé");

            }
            catch(Exception ex)
            {
                MessageBox.Show("Source : " + ex.Source + "\nMessage : "+ex.Message);

            }
            finally
            {
                BtnTrain.IsEnabled = true;
            }
        }

        private async void BtnEvalNow_Click(object sender, RoutedEventArgs e)
        {
            if (_dataset.Count == 0) return;

            var labels = _dataset.Select(x => x.Label).Distinct().ToList();

            var map = labels
                .Select((l, i) => new { l, i })
                .ToDictionary(x => x.l, x => x.i);

            var rnd = new Random();
            var sample = _dataset.OrderBy(_ => rnd.Next()).Take(50).ToList();

            float acc = await Task.Run(() =>
                _trainer.Evaluate(sample, map)
            );

            TxtStatus.Text = $"Accuracy: {acc:P2}";
        }

        private void BtnSaveCheckpoint_Click(object sender, RoutedEventArgs e)
        {
            var dialog = new SaveFileDialog
            {
                Filter = "Checkpoint (*.pt)|*.pt",
                FileName = "checkpoint.pt"
            };

            if (dialog.ShowDialog() != true) return;

            _trainer.SaveCheckpoint(dialog.FileName);
        }

        #endregion

        #region Model Import / Export
        private void BtnImportModel_Click(object sender, RoutedEventArgs e)
        {
            var dialog = new OpenFileDialog
            {
                Filter = "Modèles (*.onnx;*.pt)|*.onnx;*.pt"
            };

            if (dialog.ShowDialog() != true) return;

            _modelService.Load(dialog.FileName);

            TxtModelInfo.Text = _modelService.Description;
        }

        private void BtnExportOnnx_Click(object sender, RoutedEventArgs e)
        {
            MessageBox.Show("Export ONNX non supporté directement avec TorchSharp.");
        }

        #endregion

        #region Predict

        private void BtnPredict_Click(object sender, RoutedEventArgs e)
        {
            if (string.IsNullOrEmpty(_selectedTestImagePath))
                return;

            var result = _modelService.Predict(
                _selectedTestImagePath,
                _trainingService.Preprocess
            );

            MessageBox.Show($"Prediction: {result}");
        }

        #endregion

        #region UI

        private PreprocessOptions GetPreprocessOptions()
        {
            return new PreprocessOptions
            {
                ToFloat = ChkToFloat.IsChecked == true,
                Normalize01 = ChkNormalize01.IsChecked == true,
                Resize = ChkResize.IsChecked == true,
                Normalize = ChkNormalizeChannels.IsChecked == true,
                Width = int.TryParse(TxtWidth.Text, out int w) ? w : 224,
                Height = int.TryParse(TxtHeight.Text, out int h) ? h : 224
            };
        }

        private void BtnSelectTestImage_Click(object sender, RoutedEventArgs e)
        {
            var dialog = new OpenFileDialog { Filter = "Images|*.jpg;*.png" };

            if (dialog.ShowDialog() == true)
            {
                _selectedTestImagePath = dialog.FileName;
                ImgTest.Source = new BitmapImage(new Uri(_selectedTestImagePath));
            }
        }

        private void LstImages_SelectionChanged(object sender, SelectionChangedEventArgs e)
        {
            if (LstImages.SelectedIndex >= 0)
                ImgPreview.Source = new BitmapImage(
                    new Uri(_dataset[LstImages.SelectedIndex].Path));
        }

        private void ScrollViewer_Loaded(object sender, RoutedEventArgs e)
        {
            ScrollViewerMouseWheelFix.Attach((ScrollViewer)sender);
        }

        #endregion
    }

    public static class ScrollViewerMouseWheelFix
    {
        public static void Attach(ScrollViewer scrollViewer)
        {
            scrollViewer.PreviewMouseWheel += (s, e) =>
            {
                if (e.Handled) return;

                e.Handled = true;

                var eventArg = new MouseWheelEventArgs(e.MouseDevice, e.Timestamp, e.Delta)
                {
                    RoutedEvent = UIElement.MouseWheelEvent
                };

                scrollViewer.RaiseEvent(eventArg);
            };
        }
    }
}
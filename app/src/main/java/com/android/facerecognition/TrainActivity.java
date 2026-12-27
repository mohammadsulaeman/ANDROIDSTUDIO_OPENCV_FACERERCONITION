package com.android.facerecognition;

import android.Manifest;
import android.annotation.SuppressLint;
import android.content.DialogInterface;
import android.content.pm.ActivityInfo;
import android.content.pm.PackageManager;
import android.os.Build;
import android.os.Bundle;
import android.os.Environment;
import android.text.InputType;
import android.util.Log;
import android.view.SurfaceView;
import android.view.View;
import android.view.ViewGroup;
import android.view.WindowManager;
import android.widget.AdapterView;
import android.widget.ArrayAdapter;
import android.widget.Button;
import android.widget.EditText;
import android.widget.ListView;
import android.widget.TextView;
import android.widget.Toast;

import com.facebook.stetho.Stetho;

import org.opencv.android.BaseLoaderCallback;
import org.opencv.android.CameraBridgeViewBase;
import org.opencv.android.OpenCVLoader;
import org.opencv.core.Core;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.MatOfRect;
import org.opencv.core.Point;
import org.opencv.core.Rect;
import org.opencv.core.Scalar;
import org.opencv.core.Size;
import org.opencv.face.FaceRecognizer;
import org.opencv.face.LBPHFaceRecognizer;
import org.opencv.imgproc.Imgproc;
import org.opencv.objdetect.CascadeClassifier;

import java.io.File;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;

import static org.opencv.objdetect.Objdetect.CASCADE_SCALE_IMAGE;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import androidx.appcompat.app.AlertDialog;
import androidx.appcompat.app.AppCompatActivity;

public class TrainActivity extends AppCompatActivity implements CameraBridgeViewBase.CvCameraViewListener2 {
    private static String TAG = TrainActivity.class.getSimpleName();
    private CameraBridgeViewBase openCVCamera;
    private Mat rgba, gray;
    private CascadeClassifier classifier;
    private MatOfRect faces;
    private static final int PERMS_REQUEST_CODE = 123;
    private ArrayList<Mat> images;
    private ArrayList<String> imagesLabels;
    private Storage local;
    private String[] uniqueLabels;
    FaceRecognizer recognize;

    // Variabel untuk menyimpan koordinat Frame Panduan
    private Rect guideFrame;
    private boolean isCapturing = false; // Mencegah dialog muncul berkali-kali

    private boolean trainfaces() {
        if (images.isEmpty())
            return false;
        List<Mat> imagesMatrix = new ArrayList<>();
        for (int i = 0; i < images.size(); i++)
            imagesMatrix.add(images.get(i));
        Set<String> uniqueLabelsSet = new HashSet<>(imagesLabels);
        uniqueLabels = uniqueLabelsSet.toArray(new String[uniqueLabelsSet.size()]);

        int[] classesNumbers = new int[uniqueLabels.length];
        for (int i = 0; i < classesNumbers.length; i++)
            classesNumbers[i] = i + 1;
        int[] classes = new int[imagesLabels.size()];
        for (int i = 0; i < imagesLabels.size(); i++) {
            String label = imagesLabels.get(i);
            for (int j = 0; j < uniqueLabels.length; j++) {
                if (label.equals(uniqueLabels[j])) {
                    classes[i] = classesNumbers[j];
                    break;
                }
            }
        }
        Mat vectorClasses = new Mat(classes.length, 1, CvType.CV_32SC1);
        vectorClasses.put(0, 0, classes);

        recognize = LBPHFaceRecognizer.create(3, 8, 8, 8, 200);
        recognize.train(imagesMatrix, vectorClasses);
        return SaveImage();
    }

    public void showLabelsDialog() {
        Set<String> uniqueLabelsSet = new HashSet<>(imagesLabels);
        if (!uniqueLabelsSet.isEmpty()) {
            AlertDialog.Builder builder = new AlertDialog.Builder(this);
            builder.setTitle("Select label:");
            builder.setNegativeButton("Cancel", new DialogInterface.OnClickListener() {
                @Override
                public void onClick(DialogInterface dialog, int which) {
                    dialog.dismiss();
                    if (!images.isEmpty()) {
                        images.remove(images.size() - 1);
                    }
                    isCapturing = false; // Buka kunci agar bisa deteksi ulang
                }
            });
            builder.setCancelable(false);

            String[] uniqueLabels = uniqueLabelsSet.toArray(new String[uniqueLabelsSet.size()]);
            Arrays.sort(uniqueLabels);
            final ArrayAdapter<String> arrayAdapter = new ArrayAdapter<String>(this, android.R.layout.simple_list_item_1, uniqueLabels) {
                @Override
                public @NonNull View getView(int position, @Nullable View convertView, @NonNull ViewGroup parent) {
                    TextView textView = (TextView) super.getView(position, convertView, parent);
                    if (getResources().getBoolean(R.bool.isTablet))
                        textView.setTextSize(20);
                    else
                        textView.setTextSize(18);
                    return textView;
                }
            };
            ListView mListView = new ListView(this);
            mListView.setAdapter(arrayAdapter);
            builder.setView(mListView);

            final AlertDialog dialog = builder.show();

            mListView.setOnItemClickListener(new AdapterView.OnItemClickListener() {
                @Override
                public void onItemClick(AdapterView<?> parent, View view, int position, long id) {
                    dialog.dismiss();
                    addLabel(arrayAdapter.getItem(position));
                    Log.i(TAG, "Labels Size " + imagesLabels.size());
                }
            });
        } else {
            showEnterLabelDialog();
        }
    }

    private void showEnterLabelDialog() {
        AlertDialog.Builder builder = new AlertDialog.Builder(this);
        builder.setTitle("Please enter your name:");

        final EditText input = new EditText(this);
        input.setInputType(InputType.TYPE_CLASS_TEXT);
        builder.setView(input);

        builder.setPositiveButton("Submit", null);
        builder.setNegativeButton("Cancel", new DialogInterface.OnClickListener() {
            @Override
            public void onClick(DialogInterface dialog, int which) {
                dialog.dismiss();
                if (!images.isEmpty()) {
                    images.remove(images.size() - 1);
                }
                isCapturing = false; // Buka kunci agar bisa deteksi ulang
            }
        });
        builder.setCancelable(false);
        AlertDialog dialog = builder.create();

        dialog.setOnShowListener(new DialogInterface.OnShowListener() {
            @Override
            public void onShow(final DialogInterface dialog) {
                Button mButton = ((AlertDialog) dialog).getButton(AlertDialog.BUTTON_POSITIVE);
                mButton.setOnClickListener(new View.OnClickListener() {
                    @Override
                    public void onClick(View view) {
                        String string = input.getText().toString().trim();
                        if (!string.isEmpty()) {
                            dialog.dismiss();
                            addLabel(string);
                        }
                    }
                });
            }
        });
        dialog.getWindow().setSoftInputMode(WindowManager.LayoutParams.SOFT_INPUT_STATE_VISIBLE);
        dialog.show();
    }

    private void addLabel(String string) {
        String label = string.substring(0, 1).toUpperCase(Locale.US) + string.substring(1).trim().toLowerCase(Locale.US);
        imagesLabels.add(label);
        Log.i(TAG, "Label: " + label);
        isCapturing = false; // Buka kunci setelah nama berhasil disimpan
    }

    public boolean SaveImage() {
        File path = new File(Environment.getExternalStorageDirectory(), "TrainedData");
        path.mkdirs();
        String filename = "lbph_trained_data.xml";
        File file = new File(path, filename);
        recognize.save(file.toString());
        return file.exists();
    }

    public void cropedImages(Mat mat) {
        Rect rect_Crop = null;
        for (Rect face : faces.toArray()) {
            rect_Crop = new Rect(face.x, face.y, face.width, face.height);
        }
        Mat croped = new Mat(mat, rect_Crop);
        images.add(croped);
    }

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_train);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        Stetho.initializeWithDefaults(this);

        if (hasPermissions()) {
            Toast.makeText(this, "Permission Granted", Toast.LENGTH_SHORT).show();
            Log.i(TAG, "Permission Granted Before");
        } else {
            requestPerms();
        }

        openCVCamera = (CameraBridgeViewBase) findViewById(R.id.java_camera_view_users);
        openCVCamera.setCameraIndex(CameraBridgeViewBase.CAMERA_ID_FRONT);
        openCVCamera.setVisibility(SurfaceView.VISIBLE);
        openCVCamera.setCvCameraViewListener(this);
        local = new Storage(this);

//        Button detect = (Button) findViewById(R.id.take_picture_button_users);
//        detect.setOnClickListener(new View.OnClickListener() {
//            @Override
//            public void onClick(View view) {
//                if (gray == null || gray.total() == 0 || guideFrame == null) {
//                    Toast.makeText(getApplicationContext(), "Kamera belum siap", Toast.LENGTH_SHORT).show();
//                    return;
//                }
//
//                classifier.detectMultiScale(gray, faces, 1.1, 3, 0 | CASCADE_SCALE_IMAGE, new Size(30, 30));
//
//                if (!faces.empty()) {
//                    Rect[] facesArray = faces.toArray();
//                    if (facesArray.length > 1) {
//                        Toast.makeText(getApplicationContext(), "Hanya 1 wajah yang diperbolehkan", Toast.LENGTH_SHORT).show();
//                    } else {
//                        // Konversi koordinat wajah dari skala 'gray' ke skala asli 'rgba'
//                        double scaleX = (double) rgba.width() / (double) gray.width();
//                        double scaleY = (double) rgba.height() / (double) gray.height();
//
//                        Rect faceInGray = facesArray[0];
//                        Rect faceInRgba = new Rect(
//                                (int) (faceInGray.x * scaleX),
//                                (int) (faceInGray.y * scaleY),
//                                (int) (faceInGray.width * scaleX),
//                                (int) (faceInGray.height * scaleY)
//                        );
//
//                        // VALIDASI: Pastikan seluruh kotak wajah berada di dalam guideFrame
//                        if (isFaceInsideFrame(faceInRgba, guideFrame)) {
//                            cropedImages(gray);
//                            showLabelsDialog();
//                            Toast.makeText(getApplicationContext(), "Wajah Berhasil Terbaca!", Toast.LENGTH_SHORT).show();
//                        } else {
//                            Toast.makeText(getApplicationContext(), "Posisikan seluruh wajah Anda di dalam kotak frame!", Toast.LENGTH_SHORT).show();
//                        }
//                    }
//                } else {
//                    Toast.makeText(getApplicationContext(), "Wajah tidak terdeteksi", Toast.LENGTH_SHORT).show();
//                }
//            }
//        });
    }

    /**
     * Mengecek apakah kotak wajah berada sepenuhnya di dalam kotak frame panduan
     */
    private boolean isFaceInsideFrame(Rect face, Rect frame) {
        return face.x >= frame.x &&
                face.y >= frame.y &&
                (face.x + face.width) <= (frame.x + frame.width) &&
                (face.y + face.height) <= (frame.y + frame.height);
    }

    @SuppressLint("WrongConstant")
    private boolean hasPermissions() {
        String[] permissions = new String[]{Manifest.permission.CAMERA};
        for (String perms : permissions) {
            if (checkCallingOrSelfPermission(perms) != PackageManager.PERMISSION_GRANTED) {
                return false;
            }
        }
        return true;
    }

    private void requestPerms() {
        String[] permissions = new String[]{
                Manifest.permission.CAMERA,
                Manifest.permission.WRITE_EXTERNAL_STORAGE,
                Manifest.permission.READ_EXTERNAL_STORAGE
        };
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) {
            requestPermissions(permissions, PERMS_REQUEST_CODE);
        }
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, @NonNull String[] permissions, @NonNull int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        boolean allowed = true;
        if (requestCode == PERMS_REQUEST_CODE) {
            for (int res : grantResults) {
                allowed = allowed && (res == PackageManager.PERMISSION_GRANTED);
            }
        } else {
            allowed = false;
        }
        if (allowed) {
            Log.i(TAG, "Permission has been added");
        } else if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) {
            if (shouldShowRequestPermissionRationale(Manifest.permission.CAMERA)) {
                Toast.makeText(this, "Permission Denied.", Toast.LENGTH_SHORT).show();
            }
        }
    }

    private BaseLoaderCallback callbackLoader = new BaseLoaderCallback(this) {
        @Override
        public void onManagerConnected(int status) {
            if (status == BaseLoaderCallback.SUCCESS) {
                faces = new MatOfRect();
                openCVCamera.enableView();
                images = local.getListMat("images");
                imagesLabels = local.getListString("imagesLabels");
            } else {
                super.onManagerConnected(status);
            }
        }
    };

    @Override
    protected void onPause() {
        super.onPause();
        if (openCVCamera != null)
            openCVCamera.disableView();
    }

    @Override
    protected void onStop() {
        super.onStop();
        if (images != null && imagesLabels != null) {
            local.putListMat("images", images);
            local.putListString("imagesLabels", imagesLabels);
            Log.i(TAG, "Images have been saved");
            if (trainfaces()) {
                images.clear();
                imagesLabels.clear();
            }
        }
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        if (openCVCamera != null)
            openCVCamera.disableView();
    }

    @Override
    protected void onResume() {
        super.onResume();
        if (OpenCVLoader.initDebug()) {
            Log.i(TAG, "System Library Loaded Successfully");
            callbackLoader.onManagerConnected(BaseLoaderCallback.SUCCESS);
        } else {
            Log.i(TAG, "Unable To Load System Library");
            OpenCVLoader.initAsync(OpenCVLoader.OPENCV_VERSION, this, callbackLoader);
        }
    }

    @Override
    public void onCameraViewStarted(int width, int height) {
        rgba = new Mat();
        gray = new Mat();
        classifier = FileUtils.loadXMLS(this, "lbpcascade_frontalface_improved.xml");
    }

    @Override
    public void onCameraViewStopped() {
        rgba.release();
        gray.release();
    }

    @Override
    public Mat onCameraFrame(CameraBridgeViewBase.CvCameraViewFrame inputFrame) {
        Mat mGrayTmp = inputFrame.gray();
        Mat mRgbaTmp = inputFrame.rgba();

        int orientation = openCVCamera.getScreenOrientation();
        if (openCVCamera.isEmulator())
            Core.flip(mRgbaTmp, mRgbaTmp, 1);
        else {
            switch (orientation) {
                case ActivityInfo.SCREEN_ORIENTATION_PORTRAIT:
                case ActivityInfo.SCREEN_ORIENTATION_REVERSE_PORTRAIT:
                    Core.flip(mRgbaTmp, mRgbaTmp, 0);
                    break;
                case ActivityInfo.SCREEN_ORIENTATION_LANDSCAPE:
                case ActivityInfo.SCREEN_ORIENTATION_REVERSE_LANDSCAPE:
                    Core.flip(mRgbaTmp, mRgbaTmp, 1);
                    break;
            }
            switch (orientation) {
                case ActivityInfo.SCREEN_ORIENTATION_PORTRAIT:
                    Core.transpose(mGrayTmp, mGrayTmp);
                    Core.flip(mGrayTmp, mGrayTmp, -1);
                    break;
                case ActivityInfo.SCREEN_ORIENTATION_REVERSE_PORTRAIT:
                    Core.transpose(mGrayTmp, mGrayTmp);
                    break;
                case ActivityInfo.SCREEN_ORIENTATION_LANDSCAPE:
                    Core.flip(mGrayTmp, mGrayTmp, 1);
                    break;
                case ActivityInfo.SCREEN_ORIENTATION_REVERSE_LANDSCAPE:
                    Core.flip(mGrayTmp, mGrayTmp, 0);
                    break;
            }
        }

        gray = mGrayTmp;
        rgba = mRgbaTmp;
        Imgproc.resize(gray, gray, new Size(200, 200.0f / ((float) gray.width() / (float) gray.height())));

        // 1. Tentukan ukuran dan posisi Frame Panduan di tengah layar (misal: 55% lebar, 65% tinggi)
        int frameWidth = (int) (rgba.width() * 0.55);
        int frameHeight = (int) (rgba.height() * 0.65);
        int frameX = (rgba.width() - frameWidth) / 2;
        int frameY = (rgba.height() - frameHeight) / 2;
        guideFrame = new Rect(frameX, frameY, frameWidth, frameHeight);

        // 2. Cek deteksi wajah secara real-time
        Scalar frameColor = new Scalar(255, 0, 0, 255); // Merah (RGBA)
        if (classifier != null && !gray.empty()) {
            MatOfRect liveFaces = new MatOfRect();
            classifier.detectMultiScale(gray, liveFaces, 1.1, 3, 0 | CASCADE_SCALE_IMAGE, new Size(30, 30));
            Rect[] liveArray = liveFaces.toArray();

            if (liveArray.length == 1) {
                double scaleX = (double) rgba.width() / (double) gray.width();
                double scaleY = (double) rgba.height() / (double) gray.height();

                Rect detectedFace = new Rect(
                        (int) (liveArray[0].x * scaleX),
                        (int) (liveArray[0].y * scaleY),
                        (int) (liveArray[0].width * scaleX),
                        (int) (liveArray[0].height * scaleY)
                );

                if (isFaceInsideFrame(detectedFace, guideFrame)) {
                    frameColor = new Scalar(0, 255, 0, 255); // Hijau

                    // Jika belum sedang memproses/menampilkan dialog, langsung tangkap wajah!
                    if (!isCapturing) {
                        isCapturing = true; // Kunci proses agar tidak terpanggil berulang kali

                        // Simpan hasil crop dari frame gray saat ini
                        Mat croppedFace = new Mat(gray, liveArray[0]).clone();
                        images.add(croppedFace);

                        // Tampilkan dialog di UI Thread
                        runOnUiThread(new Runnable() {
                            @Override
                            public void run() {
                                showLabelsDialog();
                                Toast.makeText(getApplicationContext(), "Wajah Terdeteksi!", Toast.LENGTH_SHORT).show();
                            }
                        });
                    }
                }
            }
        }

        // 3. Gambar kotak frame panduan ke layar kamera
        Imgproc.rectangle(
                rgba,
                new Point(guideFrame.x, guideFrame.y),
                new Point(guideFrame.x + guideFrame.width, guideFrame.y + guideFrame.height),
                frameColor,
                5
        );

        return rgba;
    }
}
package com.android.facerecognition;


import android.content.Intent;
import android.os.Bundle;

import androidx.appcompat.app.AppCompatActivity;

import com.android.facerecognition.databinding.ActivityMainBinding;

public class MainActivity extends AppCompatActivity {

    private ActivityMainBinding binding;
    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);
        binding = ActivityMainBinding.inflate(getLayoutInflater());
        setContentView(binding.getRoot());

        binding.btnTrain.setOnClickListener(v -> {
            Intent swap = new Intent(MainActivity.this, TrainActivity.class);
            startActivity(swap);
        });

        binding.btnRecognize.setOnClickListener(v ->{
            Intent recog = new Intent(MainActivity.this,RecognizeActivity.class);
            startActivity(recog);
        });
    }
}
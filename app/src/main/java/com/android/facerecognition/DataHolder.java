package com.android.facerecognition;

import java.util.ArrayList;

public class DataHolder {
    private static DataHolder instance;
    private ArrayList<String> imagesLabels;
    private String name;

    private DataHolder() {}

    public static DataHolder getInstance() {
        if (instance == null) instance = new DataHolder();
        return instance;
    }

    public  void setName(String key){this.name = key;}
    public void setLabels(ArrayList<String> labels) {
        this.imagesLabels = labels;
    }

    public ArrayList<String> getLabels() {
        return imagesLabels;
    }
    public String getName(){
        return name;
    }
}
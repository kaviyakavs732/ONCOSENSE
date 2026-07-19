package com.oncosense.model;

import com.fasterxml.jackson.annotation.JsonInclude;

@JsonInclude(JsonInclude.Include.NON_NULL)
public class PredictionResponse {
    private boolean success;
    private String  classification;
    private boolean isMalignant;
    private double  confidence;
    private String  stage;
    private String  tumorLocation;
    private String  biRads;
    private String  cnnFinding;
    private String  recommendation;
    private String  error;

    // Getters & Setters ─────────────────────────────────────
    public boolean isSuccess()                         { return success; }
    public void    setSuccess(boolean s)               { this.success = s; }
    public String  getClassification()                 { return classification; }
    public void    setClassification(String c)         { this.classification = c; }
    public boolean isMalignant()                       { return isMalignant; }
    public void    setIsMalignant(boolean m)           { this.isMalignant = m; }
    public double  getConfidence()                     { return confidence; }
    public void    setConfidence(double c)             { this.confidence = c; }
    public String  getStage()                          { return stage; }
    public void    setStage(String s)                  { this.stage = s; }
    public String  getTumorLocation()                  { return tumorLocation; }
    public void    setTumorLocation(String t)          { this.tumorLocation = t; }
    public String  getBiRads()                         { return biRads; }
    public void    setBiRads(String b)                 { this.biRads = b; }
    public String  getCnnFinding()                     { return cnnFinding; }
    public void    setCnnFinding(String c)             { this.cnnFinding = c; }
    public String  getRecommendation()                 { return recommendation; }
    public void    setRecommendation(String r)         { this.recommendation = r; }
    public String  getError()                          { return error; }
    public void    setError(String e)                  { this.error = e; }
}

package com.local.faceswap

import android.net.Uri
import android.os.Bundle
import android.provider.OpenableColumns
import android.widget.*
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream

class MainActivity : AppCompatActivity() {
    private lateinit var tvStatus: TextView
    private lateinit var tvFaceCount: TextView
    private lateinit var btnImport: Button
    private lateinit var btnSelectFace: Button
    private lateinit var btnSelectVideo: Button
    private lateinit var btnStart: Button
    private lateinit var spinnerModels: Spinner

    // 改为列表，存多张照片
    private var faceUris: List<Uri> = emptyList()
    private var videoUri: Uri? = null
    
    private var availableSwapModels = listOf<String>()

    private val pickModels = registerForActivityResult(ActivityResultContracts.GetMultipleContents()) { uris ->
        if (uris == null || uris.isEmpty()) return@registerForActivityResult
        tvStatus.text = "正在导入模型..."
        btnImport.isEnabled = false
        
        lifecycleScope.launch {
            try {
                withContext(Dispatchers.IO) {
                    val destDir = File(filesDir, "models")
                    if (!destDir.exists()) destDir.mkdirs()
                    for (uri in uris) {
                        val originalName = getFileName(uri) ?: "unknown.onnx"
                        var targetName = originalName
                        if (originalName.contains("det_10g", ignoreCase = true)) targetName = "det_10g.onnx"
                        else if (originalName.contains("w600k", ignoreCase = true)) targetName = "w600k_r50.onnx"

                        if (targetName.endsWith(".onnx", ignoreCase = true)) {
                            contentResolver.openInputStream(uri)?.use { input ->
                                FileOutputStream(File(destDir, targetName)).use { output ->
                                    input.copyTo(output, 1 shl 20)
                                }
                            }
                        }
                    }
                }
                refreshModelList()
                tvStatus.text = "导入完成！请从上方下拉框选择换脸模型。"
            } catch (e: Throwable) {
                tvStatus.text = "导入出错：${e.message}"
            } finally {
                btnImport.isEnabled = true
            }
        }
    }

    // 🌟 核心改动：多选照片
    private val pickFace = registerForActivityResult(ActivityResultContracts.GetMultipleContents()) { uris ->
        if (!uris.isNullOrEmpty()) {
            faceUris = uris
            tvFaceCount.text = "已选择 ${faceUris.size} 张人脸照片（用于特征融合）"
            checkReady()
        }
    }

    private val pickVideo = registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri != null) {
            videoUri = uri
            tvStatus.text = "已选目标视频"
            checkReady()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        
        tvStatus = findViewById(R.id.tvStatus)
        tvFaceCount = findViewById(R.id.tvFaceCount)
        btnImport = findViewById(R.id.btnImport)
        btnSelectFace = findViewById(R.id.btnSelectFace)
        btnSelectVideo = findViewById(R.id.btnSelectVideo)
        btnStart = findViewById(R.id.btnStart)
        spinnerModels = findViewById(R.id.spinnerModels)

        btnImport.setOnClickListener { pickModels.launch("*/*") }
        
        // 调起多选
        btnSelectFace.setOnClickListener { pickFace.launch("image/*") }
        
        btnSelectVideo.setOnClickListener { pickVideo.launch("video/*") }
        
        btnStart.setOnClickListener {
            val selectedModel = spinnerModels.selectedItem?.toString() ?: ""
            tvStatus.text = "准备就绪！\n模型: $selectedModel\n照片: ${faceUris.size}张\n目标视频: $videoUri\n(下一批接入底层换脸引擎)"
        }

        refreshModelList()
    }

    private fun refreshModelList() {
        val destDir = File(filesDir, "models")
        val files = destDir.listFiles { _, name -> name.endsWith(".onnx", ignoreCase = true) } ?: emptyArray()
        
        val hasDet = files.any { it.name == "det_10g.onnx" }
        val hasArc = files.any { it.name == "w600k_r50.onnx" }
        
        availableSwapModels = files.filter { 
            it.name != "det_10g.onnx" && it.name != "w600k_r50.onnx" 
        }.map { it.name }
        
        if (availableSwapModels.isNotEmpty()) {
            spinnerModels.adapter = ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item, availableSwapModels)
        }

        val ready = hasDet && hasArc && availableSwapModels.isNotEmpty()
        if (ready) {
            btnSelectFace.isEnabled = true
            btnSelectVideo.isEnabled = true
            checkReady()
        } else {
            btnSelectFace.isEnabled = false
            btnSelectVideo.isEnabled = false
            btnStart.isEnabled = false
            if (files.isNotEmpty()) tvStatus.text = "模型不全：还需要检测(det_10g)和特征(w600k)模型。"
        }
    }

    private fun checkReady() {
        val modelsReady = availableSwapModels.isNotEmpty()
        if (modelsReady && faceUris.isNotEmpty() && videoUri != null) {
            btnStart.isEnabled = true
            tvStatus.text = "准备就绪！点“开始换脸”测试。"
        } else if (modelsReady && faceUris.isNotEmpty()) {
            tvStatus.text = "已选 ${faceUris.size} 张人脸，请选择目标视频。"
        } else if (modelsReady && videoUri != null) {
            tvStatus.text = "已选视频，请选择人脸照片。"
        }
    }

    private fun getFileName(uri: Uri): String? {
        var result: String? = null
        if (uri.scheme == "content") {
            val cursor = contentResolver.query(uri, null, null, null, null)
            try {
                if (cursor != null && cursor.moveToFirst()) {
                    val index = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                    if (index != -1) result = cursor.getString(index)
                }
            } finally {
                cursor?.close()
            }
        }
        if (result == null) {
            result = uri.path
            val cut = result?.lastIndexOf('/') ?: -1
            if (cut != -1) result = result?.substring(cut + 1)
        }
        return result
    }
}
// ...前面代码保持不变...

        btnStart.setOnClickListener {
            btnStart.isEnabled = false
            tvStatus.text = "正在提取视频第一帧并执行“移植”换脸..."
            
            lifecycleScope.launch {
                try {
                    withContext(Dispatchers.IO) {
                        if (engine == null) {
                            engine = SwapEngine(File(filesDir, "models").absolutePath)
                        }
                        
                        val bitmaps = faceUris.map { 
                            android.provider.MediaStore.Images.Media.getBitmap(contentResolver, it) 
                        }
                        val avgFeature = engine!!.getAvgFaceFeature(bitmaps)

                        val retriever = android.media.MediaMetadataRetriever()
                        retriever.setDataSource(this@MainActivity, videoUri)
                        val firstFrame = retriever.getFrameAtTime(0) ?: throw Exception("无法读取视频帧")
                        retriever.release()

                        // 🌟 注意这里：直接调用 swapFrame，内部已经实现了完全替换和边缘渐变
                        val resultBmp = engine!!.swapFrame(firstFrame, avgFeature)

                        withContext(Dispatchers.Main) {
                            ivResult.setImageBitmap(resultBmp)
                            tvStatus.text = "换脸成功！请查看人物五官是否已完全变成照片里的人。"
                        }
                    }
                } catch (e: Throwable) {
                    tvStatus.text = "换脸失败：${e.message}"
                } finally {
                    btnStart.isEnabled = true
                }
            }
        }

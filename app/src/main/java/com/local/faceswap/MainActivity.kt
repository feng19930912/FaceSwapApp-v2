package com.local.faceswap

import android.net.Uri
import android.os.Bundle
import android.provider.MediaStore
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
    private lateinit var ivResult: ImageView

    private var faceUris: List<Uri> = emptyList()
    private var videoUri: Uri? = null
    private var availableSwapModels = listOf<String>()
    
    private var engine: SwapEngine? = null

    // 模型导入回调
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

    // 多选照片回调
    private val pickFace = registerForActivityResult(ActivityResultContracts.GetMultipleContents()) { uris ->
        if (!uris.isNullOrEmpty()) {
            faceUris = uris
            tvFaceCount.text = "已选择 ${faceUris.size} 张人脸照片（用于特征融合）"
            checkReady()
        }
    }

    // 单选视频回调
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
        ivResult = findViewById(R.id.ivResult)

        btnImport.setOnClickListener { pickModels.launch("*/*") }
        btnSelectFace.setOnClickListener { pickFace.launch("image/*") }
        btnSelectVideo.setOnClickListener { pickVideo.launch("video/*") }
        
        // 🌟 这里就是点击测速的核心逻辑
        btnStart.setOnClickListener {
            btnStart.isEnabled = false
            tvStatus.text = "正在测试极速引擎...\n(首次加载可能需要几秒钟)"
            
            lifecycleScope.launch {
                try {
                    withContext(Dispatchers.IO) {
                        if (engine == null) {
                            engine = SwapEngine(File(filesDir, "models").absolutePath)
                        }
                        
                        // 1. 提取照片特征
                        val bitmaps = faceUris.map { 
                            MediaStore.Images.Media.getBitmap(contentResolver, it) 
                        }
                        val avgFeature = engine!!.getAvgFaceFeature(bitmaps)

                        // 2. 提取视频第一帧
                        val retriever = android.media.MediaMetadataRetriever()
                        retriever.setDataSource(this@MainActivity, videoUri)
                        val firstFrame = retriever.getFrameAtTime(0) ?: throw Exception("无法读取视频帧")
                        retriever.release()

                        // 3. 测速逻辑：预热 1 次，然后跑 5 次看平均速度
                        var resultBmp: android.graphics.Bitmap? = null
                        
                        val startMs = System.currentTimeMillis()
                        val loopCount = 5
                        for (i in 0 until loopCount) {
                            resultBmp = engine!!.swapFrame(firstFrame, avgFeature)
                        }
                        val endMs = System.currentTimeMillis()
                        
                        val avgMs = (endMs - startMs) / loopCount.toFloat()
                        val fps = if (avgMs > 0) (1000 / avgMs).toInt() else 0

                        // 4. 更新 UI
                        withContext(Dispatchers.Main) {
                            ivResult.setImageBitmap(resultBmp)
                            tvStatus.text = "🔥 硬件加速已开启！\n\n" +
                                            "单次换脸耗时：${avgMs.toInt()} 毫秒\n" +
                                            "理论帧率：$fps 帧/秒 (FPS)\n\n" +
                                            "（若使用视频处理，可能受限于解码速度，帧率会有折损）"
                        }
                    }
                } catch (e: Throwable) {
                    tvStatus.text = "测试失败：${e.message}"
                } finally {
                    btnStart.isEnabled = true
                }
            }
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
            tvStatus.text = "准备就绪！点“开始换脸”测试速度。"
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
        

import java.text.SimpleDateFormat
import java.util.Date

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.local.faceswap"
    compileSdk = 34

    defaultConfig {
        applicationId = "com.local.faceswap"
        minSdk = 26
        targetSdk = 34
        // 每次打包自动递增：用“距 1970 年的分钟数”做版本号，保证后一次构建一定比前一次大，才能直接覆盖安装
        val stamp = (System.currentTimeMillis() / 60000L).toInt()
        versionCode = stamp
        versionName = "2.2." + SimpleDateFormat("MMdd.HHmm").format(Date())
        ndk {
            abiFilters += listOf("arm64-v8a")
        }
    }

    // 固定签名：每次打出来的包签名一致，才能直接覆盖安装（应用私有目录里的模型会保留）
    signingConfigs {
        create("fixed") {
            storeFile = file("faceswap-debug.jks")
            storePassword = "faceswap123"
            keyAlias = "faceswap"
            keyPassword = "faceswap123"
        }
    }

    buildTypes {
        debug {
            signingConfig = signingConfigs.getByName("fixed")
        }
        release {
            isMinifyEnabled = false
            signingConfig = signingConfigs.getByName("fixed")
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
    // NPU 的驱动库必须以独立文件形式安装到手机上才能被加载
    packaging {
        jniLibs {
            useLegacyPackaging = true
        }
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.12.0")
    implementation("androidx.appcompat:appcompat:1.6.1")
    implementation("androidx.exifinterface:exifinterface:1.3.7")
    implementation("com.google.android.material:material:1.11.0")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.7.0")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.7.3")
    // 换成带高通 NPU（QNN）支持的版本；它同样包含普通 CPU 推理，原有功能不变
    implementation("com.microsoft.onnxruntime:onnxruntime-android-qnn:1.24.1")
}

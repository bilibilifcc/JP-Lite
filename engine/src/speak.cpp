#include <QtCore>
#include <cstdio>
static QByteArray run(const QString &program,const QStringList &args,const QByteArray &input, const QString &role={}){

    QProcess p;
    auto env=QProcessEnvironment::systemEnvironment();
    env.insert("EX_PET_LORA",role);
    p.setProcessEnvironment(env);
    p.start(QCoreApplication::applicationDirPath()+"/"+program,args);
    if(!p.waitForStarted()) throw p.errorString();
    p.write(input);
    p.closeWriteChannel();
    if(!p.waitForFinished(90000)){p.kill();p.waitForFinished();throw QString("Timeout");}
    const QByteArray status=p.readAllStandardError();
    if(!status.isEmpty())std::fwrite(status.constData(),1,status.size(),stderr);
    if(p.exitCode()!=0||p.exitStatus()!=QProcess::NormalExit) throw QString("Failed: ")+program;
    return p.readAllStandardOutput();
}
int main(int argc,char **argv){
    QCoreApplication app(argc,argv);
    try{
        auto args=app.arguments();
        if(args.size()<3||args.size()>5)throw QString("speak.exe <voice.safetensors> <Japanese text or UTF-8 .txt> [output.wav] [seed]");
        auto role=QFileInfo(args.takeAt(1)).absoluteFilePath();
        const auto target=QFileInfo(args.value(2,"speech.wav")).absoluteFilePath();
        if(!target.endsWith(".wav",Qt::CaseInsensitive)||QFileInfo::exists(target)) throw QString("Use a new .wav filename");
        QByteArray text=args[1].toUtf8();
        if(args[1].endsWith(".txt",Qt::CaseInsensitive)){
            QFile file(args[1]);
            if(!file.open(QIODevice::ReadOnly)||file.size()>65536)throw QString("Invalid text file");
            text=file.readAll();
        }
        if(!QDir::setCurrent(app.applicationDirPath()))throw QString("Missing runtime");
        const auto phones=run("frontend.exe",{},text);
        auto pcm=run("voice.exe",{"8","1.0",args.value(3,"4321")},phones,role);
        if(pcm.isEmpty()||pcm.size()%2)throw QString("Bad audio");
        QFile file(target);
        if(!file.open(QIODevice::NewOnly|QIODevice::WriteOnly)) throw file.errorString();
        QDataStream w(&file);
        w.setByteOrder(QDataStream::LittleEndian);
        w.writeRawData("RIFF",4);w<<quint32(36+pcm.size());w.writeRawData("WAVEfmt ",8);
        w<<quint32(16)<<quint16(1)<<quint16(1)<<quint32(44100)<<quint32(88200)<<quint16(2)<<quint16(16);
        w.writeRawData("data",4);w<<quint32(pcm.size());
        w.writeRawData(pcm.constData(),pcm.size());
        if(w.status()!=QDataStream::Ok||!file.flush())throw QString("WAV write failed");
        return 0;
    }catch(const QString &msg){fprintf(stderr,"%s\n",msg.toUtf8().constData());return 1;}
}
